"""Read-only RViz animation of exported taught scouting segments."""
import argparse
import time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray
from motion_planning.frozen_preview import VisualTree
from tasks.scout_workspace import load_route


def point(x):
    return Point(x=float(x[0]),y=float(x[1]),z=float(x[2]))


class Preview(Node):
    def __init__(self,a):
        super().__init__('scout_rviz_preview')
        self.state,self.names,self.segments=load_route(a.session,a.urdf)
        self.tree=VisualTree(a.urdf)
        if self.tree.root!='world': raise ValueError('Expected world root')
        self.moving={self.tree.root:False}
        for p,c,j,_,_ in self.tree.joints:
            self.moving[c]=self.moving[p] or j.get('name') in self.names
        self.speed=a.speed
        self.ends=np.cumsum([s[1][-1] for s in self.segments])
        self.start=time.monotonic()
        self.pub=self.create_publisher(MarkerArray,'/scouting/trajectory_preview',QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        W=self.tree.transforms(self.state)['arm_b_base']
        self.path=np.concatenate([s[3][:,:3,3] for s in self.segments])@W[:3,:3].T+W[:3,3]
        self.stops=np.vstack([s[3][-1,:3,3] for s in self.segments])@W[:3,:3].T+W[:3,3]
        self.create_timer(.05,self.update)
        self.get_logger().info('Read-only preview: /scouting/trajectory_preview (MarkerArray, world). No robot commands.')

    def marker(self,ns,i,typ,color):
        m=Marker(); m.header.frame_id='world'; m.header.stamp=self.get_clock().now().to_msg()
        m.ns=ns; m.id=i; m.type=typ; m.action=Marker.ADD; m.pose.orientation.w=1.
        m.color.r,m.color.g,m.color.b,m.color.a=map(float,color)
        return m

    def update(self):
        elapsed=min((time.monotonic()-self.start)%(self.ends[-1]/self.speed+2)*self.speed,self.ends[-1])
        k=min(len(self.segments)-1,int(np.searchsorted(self.ends,elapsed,side='right')))
        _,t,q,_=self.segments[k]; local=elapsed-(self.ends[k-1] if k else 0.)
        u=float(np.clip(local/t[-1],0,1)); angles=q[0]+(3*u*u-2*u*u*u)*(q[-1]-q[0])
        F=self.tree.transforms({**self.state,**dict(zip(self.names,angles))})
        markers=[]
        for i,(link,T,g) in enumerate(self.tree.visuals):
            if not self.moving[link]: continue
            A=F[link]@T
            m=self.marker('scout_arm_b',i,Marker.MESH_RESOURCE if g.tag=='mesh' else Marker.CUBE,(.1,.75,1.,.65))
            m.pose.position=point(A[:3,3]); m.pose.orientation.x,m.pose.orientation.y,m.pose.orientation.z,m.pose.orientation.w=map(float,Rotation.from_matrix(A[:3,:3]).as_quat())
            if g.tag=='mesh':
                m.mesh_resource=g.get('filename'); m.mesh_use_embedded_materials=False
                size=np.fromstring(g.get('scale','1 1 1'),sep=' ')
            else: size=np.fromstring(g.get('size'),sep=' ')
            m.scale.x,m.scale.y,m.scale.z=map(float,size); markers.append(m)
        m=self.marker('scout_tcp_path',0,Marker.LINE_STRIP,(1.,.65,.1,1.)); m.scale.x=.008; m.points=[point(p) for p in self.path]; markers.append(m)
        m=self.marker('scout_stops',0,Marker.SPHERE_LIST,(.2,1.,.3,1.)); m.scale.x=m.scale.y=m.scale.z=.025; m.points=[point(p) for p in self.stops]; markers.append(m)
        self.pub.publish(MarkerArray(markers=markers))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--session',required=True); p.add_argument('--urdf',default='urdf/cell_robotiq.urdf'); p.add_argument('--speed',type=float,default=4.); a=p.parse_args()
    if not np.isfinite(a.speed) or a.speed<=0: p.error('--speed must be positive and finite')
    rclpy.init(); node=None
    try:
        node=Preview(a); rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        if node is not None: node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__=='__main__': main()
