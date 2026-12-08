"""Frozen trajectory preview. Publishes only dedicated RViz markers, never commands."""
from pathlib import Path
from collections import deque
import time
import numpy as np
import PyKDL as kdl
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseArray, Point
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import Buffer, TransformListener, TransformException
from .robot_kinematics import RobotKinematics, pose_matrix, errors, jarray
from .trajectory_planner import TrajectoryPlanner
from .motion_limits import MotionLimits

class TrajectoryVisualizer(Node):
    """Freeze first fresh valid waypoint set; preview moving kinematic skeleton.

    Inputs: /joint_states, /grasp/base_waypoints and TF2. Output:
    /grasp/trajectory_preview (MarkerArray), deliberately separate from live
    grasp markers. Restart to capture a different observation. The preview
    remains frozen and is not valid for physical execution.
    """
    def __init__(self, limits=None):
        super().__init__('trajectory_visualizer')
        for name,value in [('urdf',str(Path(__file__).resolve().parents[1]/'urdf/cell_robotiq.urdf')),('base_frame','arm_b_base'),('tcp_frame','arm_b_tcp')]:
            self.declare_parameter(name,value)
        self.base=self.get_parameter('base_frame').value; self.tip=self.get_parameter('tcp_frame').value
        self.model=RobotKinematics(self.get_parameter('urdf').value,self.base,self.tip)
        self.limits = limits if limits is not None else MotionLimits()
        self.limits.check_urdf(self.get_parameter('urdf').value, self.model.names)
        self.planner=TrajectoryPlanner(self.model, velocity=self.limits.velocity, acceleration=self.limits.acceleration)
        self.buffer=Buffer(); self.listener=TransformListener(self.buffer,self)
        self.joints=deque(maxlen=100); self.target=None; self.plan=None; self.last_key=None
        self.pub=self.create_publisher(MarkerArray,'/grasp/trajectory_preview',1)
        self.create_subscription(JointState,'/joint_states',self.on_joints,qos_profile_sensor_data)
        self.create_subscription(PoseArray,'/grasp/base_waypoints',self.on_target,10)
        self.create_timer(.1,self.update)
        self.get_logger().info('Waiting for fresh waypoints and matching FK/TF; preview only')

    def on_joints(self,msg):
        try:
            q=np.array([msg.position[msg.name.index(n)] for n in self.model.names])
            if np.isfinite(q).all(): self.joints.append((Time.from_msg(msg.header.stamp),q))
        except (ValueError,IndexError): pass

    def on_target(self,msg):
        if self.plan is None:
            self.target=msg if msg.header.frame_id==self.base and len(msg.poses)==3 else None

    def freeze(self):
        if self.target is None: return
        msg=self.target; stamp=Time.from_msg(msg.header.stamp); now=self.get_clock().now().nanoseconds
        if stamp.nanoseconds==0 or not 0<=(now-stamp.nanoseconds)/1e9<=5 or stamp.nanoseconds==self.last_key: return
        for jt,q in reversed(self.joints):
            if jt.nanoseconds==0 or not 0<=(now-jt.nanoseconds)/1e9<=.5: continue
            try: tr=self.buffer.lookup_transform(self.base,self.tip,jt).transform
            except TransformException: continue
            break
        else: return
        self.last_key=stamp.nanoseconds
        try:
            ep,er=errors(self.model.fk(q),pose_matrix(tr.translation,tr.rotation))
            if ep>.001 or er>np.deg2rad(.2): raise ValueError('FK/TF mismatch')
            targets=[pose_matrix(p.position,p.orientation) for p in msg.poses]
            self.plan=self.planner.plan(q,targets); self.start=time.monotonic()
            self.get_logger().info(f'Frozen preview: {len(self.plan.time)} samples, {self.plan.time[-1]:.2f} s nominal duration; NOT collision checked; restart to refresh')
            self.get_logger().info('Stage durations (s): '+str([round(float(self.plan.time[self.plan.stage==i][-1]-(self.plan.time[self.plan.stage<i][-1] if i else 0)),2) for i in range(3)]))
        except Exception as exc:
            self.plan=None; self.get_logger().warn(f'Preview rejected: {exc}')

    def marker(self,idx,typ,color,width):
        m=Marker(); m.header.frame_id=self.base; m.header.stamp=self.get_clock().now().to_msg()
        m.ns='frozen_trajectory'; m.id=idx; m.type=typ; m.action=Marker.ADD; m.pose.orientation.w=1.
        m.color.r,m.color.g,m.color.b,m.color.a=color
        m.scale.x=m.scale.y=m.scale.z=width
        m.lifetime.sec=1
        return m

    @staticmethod
    def point(p): return Point(x=float(p[0]),y=float(p[1]),z=float(p[2]))

    def update(self):
        if self.plan is None:
            self.freeze()
            if self.plan is None: return
        p=self.plan; elapsed=(time.monotonic()-self.start)%(p.time[-1]+1.0)
        idx=min(len(p.time)-1,int(np.searchsorted(p.time,elapsed)))
        markers=[]
        for stage,color in enumerate([(0.2,.6,1.,1.),(1.,.55,.1,1.),(.2,.9,.4,1.)]):
            ids=np.flatnonzero(p.stage==stage); ids=np.r_[ids[0]-1,ids] if stage else ids
            m=self.marker(stage,Marker.LINE_STRIP,color,.004)
            m.points=[self.point(x) for x in p.tcp[ids,:3,3]]; markers.append(m)
        # KDL segment origins, including fixed tool offsets; skeleton only.
        m=self.marker(3,Marker.LINE_STRIP,(.8,.25,1.,1.),.012)
        m.points=[self.point([0,0,0])]
        for n in range(1,self.model.chain.getNrOfSegments()+1):
            f=kdl.Frame(); rc=self.model.fk_solver.JntToCart(jarray(p.q[idx]),f,n)
            if rc<0: return
            m.points.append(self.point([f.p[i] for i in range(3)]))
        markers.append(m)
        T=p.tcp[idx]
        for i,col in enumerate([(1.,0.,0.,1.),(0.,1.,0.,1.),(0.,.4,1.,1.)]):
            m=self.marker(4+i,Marker.ARROW,col,.003); m.scale.y=.007; m.scale.z=.009
            m.points=[self.point(T[:3,3]),self.point(T[:3,3]+.045*T[:3,i])]; markers.append(m)
        self.pub.publish(MarkerArray(markers=markers))

def main():
    rclpy.init(); node=None
    try:
        node=TrajectoryVisualizer(); rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        if node is not None: node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__=='__main__': main()
