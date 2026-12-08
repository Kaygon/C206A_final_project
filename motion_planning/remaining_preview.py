"""Read existing frozen file, preview remaining path; never writes or commands."""
import argparse,time
import numpy as np
from scipy.spatial.transform import Rotation
import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker,MarkerArray
from geometry_msgs.msg import Point
from .frozen_preview import VisualTree
from .remaining_plan import RemainingPlan

class Preview(Node):
    def __init__(self,plan,urdf,jaw):
        super().__init__('remaining_preview'); self.plan=plan; self.tree=VisualTree(urdf); self.jaw=jaw; self.start=time.monotonic(); self.pub=self.create_publisher(MarkerArray,'/grasp/remaining_mesh_preview',1)
        self.moving={self.tree.root:False}
        for p,c,j,T,a in self.tree.joints: self.moving[c]=self.moving[p] or j.get('name') in plan.model.names
        self.create_timer(.1,self.tick); self.get_logger().info('SHA256: '+plan.digest+'; remaining path, hypothetical jaw closure; no carried object mesh; preview only')
    def tick(self):
        d1,d2=self.plan.duration(1),self.plan.duration(2); t=(time.monotonic()-self.start)%(d1+2+d2+1)
        if t<d1: q=self.plan.curve(1,t); jaw=1.
        elif t<d1+2: q=self.plan.curve(1,d1); jaw=1+(self.jaw-1)*(t-d1)/2
        else: q=self.plan.curve(2,t-d1-2); jaw=self.jaw
        state={**self.plan.state,**dict(zip(self.plan.model.names,q)),'sb_shoulder45_bimanual_arm_b_gripper_width_joint':jaw}
        F=self.tree.transforms(state); B=np.linalg.inv(F['arm_b_base']); markers=[]
        for k,(link,T,g) in enumerate(self.tree.visuals):
            if not self.moving[link]: continue
            A=B@F[link]@T; m=Marker(); m.header.frame_id='arm_b_base'; m.header.stamp=self.get_clock().now().to_msg(); m.ns='remaining_visual'; m.id=k; m.type=Marker.MESH_RESOURCE if g.tag=='mesh' else Marker.CUBE; m.action=Marker.ADD; m.pose.position=Point(x=float(A[0,3]),y=float(A[1,3]),z=float(A[2,3])); m.pose.orientation.x,m.pose.orientation.y,m.pose.orientation.z,m.pose.orientation.w=map(float,Rotation.from_matrix(A[:3,:3]).as_quat()); m.color.r,m.color.g,m.color.b,m.color.a=.3,.8,1.,.65; m.lifetime.sec=1
            if g.tag=='mesh': m.mesh_resource=g.get('filename'); m.mesh_use_embedded_materials=False; s=np.fromstring(g.get('scale','1 1 1'),sep=' ')
            else: s=np.fromstring(g.get('size'),sep=' ')
            m.scale.x,m.scale.y,m.scale.z=map(float,s); markers.append(m)
        self.pub.publish(MarkerArray(markers=markers))
def main():
    p=argparse.ArgumentParser(); p.add_argument('--trajectory',default='frozen_trajectory.npz'); p.add_argument('--urdf',default='urdf/cell_robotiq.urdf'); p.add_argument('--jaw-fraction',type=float,required=True); a=p.parse_args()
    if not 0<=a.jaw_fraction<=1: raise ValueError('Invalid hypothetical jaw fraction')
    plan=RemainingPlan(a.trajectory,a.urdf); rclpy.init(); node=Preview(plan,a.urdf,a.jaw_fraction)
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally: node.destroy_node(); rclpy.shutdown()
if __name__=='__main__': main()
