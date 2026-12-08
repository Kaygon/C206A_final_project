"""Read-only first-stage Standard Bots hardware adapter.

Does not start external-control sessions or create hardware command publishers.
Separates hardware feedback from perception/planning for future execution.
"""
from pathlib import Path
import time
import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray


class ArmController:
    """Monitor one configured robot; angles in radians, jaw fraction unitless.

    Args: node: ROS node; arm: entry from config.yaml. Feedback timestamps are
    monotonic receipt times, not proof that the hardware sample itself is fresh.
    No commands are issued. External feedback may be absent outside a session.
    """
    def __init__(self,node,arm):
        self.node=node; self.prefix='/'+arm['bot_id']; self.hardware=None; self.external=None; self.gripper=None
        self.subs=[node.create_subscription(JointState,self.prefix+'/ro1/hardware/joint_state',self.on_hardware,qos_profile_sensor_data),
                   node.create_subscription(JointState,self.prefix+'/external/robot_joints',self.on_external,qos_profile_sensor_data),
                   node.create_subscription(Float64MultiArray,self.prefix+'/external/robot_gripper',self.on_gripper,QoSProfile(depth=10,reliability=ReliabilityPolicy.RELIABLE))]

    @staticmethod
    def sample(msg):
        q=np.asarray(msg.position[:6],dtype=float)
        if q.shape!=(6,) or not np.isfinite(q).all(): return None
        if msg.name and list(msg.name[:6])!=[f'joint{i}' for i in range(6)]:
            # Preserve starter's ordering but require operator review if named differently.
            return (time.monotonic(),q,tuple(msg.name[:6]))
        return (time.monotonic(),q,tuple(msg.name[:6]))

    def on_hardware(self,msg): self.hardware=self.sample(msg)
    def on_external(self,msg): self.external=self.sample(msg)
    def on_gripper(self,msg):
        self.gripper=(time.monotonic(),float(msg.data[0])) if len(msg.data) and np.isfinite(msg.data[0]) else None

    def snapshot(self,max_age=.3):
        """Return fresh hardware sample or raise; no motion side effects."""
        if self.hardware is None or time.monotonic()-self.hardware[0]>max_age: raise RuntimeError('Missing/stale hardware joint feedback')
        return self.hardware[1].copy()

    def report(self):
        try: q=self.snapshot()
        except RuntimeError as e: self.node.get_logger().warn(str(e)); return
        ext='unavailable/stale'
        if self.external is not None and time.monotonic()-self.external[0]<=.3:
            ext=f'joint difference {np.max(np.abs(self.external[1]-q)):.4f} rad'
        grip='unavailable/stale' if self.gripper is None or time.monotonic()-self.gripper[0]>.3 else f'{self.gripper[1]:.4f}'
        self.node.get_logger().info(f'Hardware q(deg)={np.round(np.degrees(q),2)} | names={self.hardware[2]} | external={ext} | gripper={grip}; READ ONLY')


class Preflight(Node):
    def __init__(self):
        super().__init__('arm_controller_preflight')
        self.declare_parameter('arm','arm_b'); self.declare_parameter('config',str(Path(__file__).resolve().parents[1]/'config.yaml'))
        with open(self.get_parameter('config').value) as f: cfg=yaml.safe_load(f)
        self.arm=ArmController(self,cfg['arms'][self.get_parameter('arm').value]); self.create_timer(1.,self.arm.report)


def main():
    rclpy.init(); node=None
    try: node=Preflight(); rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        if node is not None: node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__=='__main__': main()
