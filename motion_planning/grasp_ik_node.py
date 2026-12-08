"""Read-only ROS2 diagnostics: validate FK against TF then solve three waypoints.

Subscribes to joint states and base waypoints, listens to TF. No command
publishers, controller clients, trajectory execution or robot state changes.
"""
from pathlib import Path
from collections import deque
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseArray
from tf2_ros import Buffer, TransformListener, TransformException
from .robot_kinematics import RobotKinematics, pose_matrix, errors


class GraspIKNode(Node):
    """Validate the local model using a timestamp-matched joint state and TF.

    Inputs: /joint_states (rad), /grasp/base_waypoints (m, quaternion xyzw).
    Output: terminal diagnostics only; waypoint order pre-grasp, grasp, lift.
    No trajectory or collision certification is performed.
    """
    def __init__(self):
        super().__init__('grasp_ik_node')
        self.declare_parameter('urdf',str(Path(__file__).resolve().parents[1]/'urdf/cell_robotiq.urdf'))
        self.declare_parameter('base_frame','arm_b_base')
        self.declare_parameter('tcp_frame','arm_b_tcp')
        self.base=self.get_parameter('base_frame').value; self.tip=self.get_parameter('tcp_frame').value
        self.model=RobotKinematics(self.get_parameter('urdf').value,self.base,self.tip)
        self.buffer=Buffer(); self.listener=TransformListener(self.buffer,self)
        self.joints=deque(maxlen=100); self.waypoints=None; self.last_key=None
        self.create_subscription(JointState,'/joint_states',self.on_joints,qos_profile_sensor_data)
        self.create_subscription(PoseArray,'/grasp/base_waypoints',self.on_waypoints,10)
        self.create_timer(.2,self.check)
        self.get_logger().info('Read-only IK diagnostics; joint order: '+', '.join(self.model.names))

    def on_joints(self,msg):
        try:
            q=np.array([msg.position[msg.name.index(n)] for n in self.model.names])
            if np.isfinite(q).all(): self.joints.append((Time.from_msg(msg.header.stamp),q))
        except (ValueError,IndexError): pass

    def on_waypoints(self,msg):
        self.waypoints=msg if len(msg.poses)==3 and msg.header.frame_id==self.base else None

    def check(self):
        if not self.joints or self.waypoints is None: return
        msg=self.waypoints; now=self.get_clock().now().nanoseconds
        key=(msg.header.stamp.sec,msg.header.stamp.nanosec)
        if key==self.last_key: return
        age=(now-Time.from_msg(msg.header.stamp).nanoseconds)/1e9
        if not 0<=age<=5: return
        # The newest joint sample may be slightly ahead of available TF.
        # Select the newest fresh sample with an exact-time TF lookup.
        for stamp,q in reversed(self.joints):
            if stamp.nanoseconds==0 or not 0<=(now-stamp.nanoseconds)/1e9<=.5:
                continue
            try:
                tr=self.buffer.lookup_transform(self.base,self.tip,stamp).transform
                break
            except TransformException:
                continue
        else:
            self.get_logger().warn('Waiting for fresh timestamp-matched joint state and TF', throttle_duration_sec=2.0)
            return
        self.last_key=key
        try:
            ep,er=errors(self.model.fk(q),pose_matrix(tr.translation,tr.rotation))
            self.get_logger().info(f'FK vs TF: {ep*1000:.4f} mm, {np.degrees(er):.4f} deg')
            if ep>.001 or er>np.deg2rad(.2):
                raise ValueError('FK validation failed; refusing IK diagnostics')
            if np.any(q<self.model.lower-1e-6) or np.any(q>self.model.upper+1e-6):
                raise ValueError('Measured joints outside URDF limits')
            self.get_logger().info('Current q (deg): '+np.array2string(np.degrees(q),precision=2))
            seed=q
            for label,pose in zip(('pre','grasp','lift'),msg.poses):
                target=pose_matrix(pose.position,pose.orientation)
                rc,out,(p,r)=self.model.solve(target,seed)
                valid=rc>=0 and p<=.001 and r<=np.deg2rad(.2) and np.all(out>=self.model.lower-1e-6) and np.all(out<=self.model.upper+1e-6)
                self.get_logger().info(f'{label}: code={rc}, residual={p*1000:.3f} mm / {np.degrees(r):.3f} deg, q(deg)={np.round(np.degrees(out),2)}, max step={np.max(np.abs(np.degrees(out-seed))):.2f} deg')
                if not valid: raise ValueError(label+' IK failed validation')
                seed=out
            self.get_logger().info('All three IK hypotheses validated numerically; NOT collision checked or executable.')
        except Exception as exc:
            self.get_logger().warn(str(exc))


def main():
    rclpy.init(); node=None
    try:
        node=GraspIKNode(); rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        if node is not None: node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__=='__main__': main()
