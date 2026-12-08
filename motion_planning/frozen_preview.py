"""Freeze and display the complete moving visual geometry; no robot commands."""
from pathlib import Path
import hashlib
import os
import time
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
import rclpy
from visualization_msgs.msg import Marker, MarkerArray
from .trajectory_visualizer import TrajectoryVisualizer
from .collision_checker import origin

class VisualTree:
    """URDF visual geometry and full-tree FK, including mimic joints (SI units)."""
    def __init__(self,path):
        root=ET.parse(path).getroot(); joints=root.findall('joint')
        children={j.find('child').get('link') for j in joints}
        roots={l.get('name') for l in root.findall('link')}-children
        if len(roots)!=1: raise ValueError('Expected one root')
        self.root=roots.pop(); self.joints=[]; self.required=[]; known={self.root}; pending=list(joints)
        while pending:
            ready=[j for j in pending if j.find('parent').get('link') in known]
            if not ready: raise ValueError('Disconnected URDF')
            for j in ready:
                p=j.find('parent').get('link'); c=j.find('child').get('link'); a=j.find('axis')
                axis=np.fromstring(a.get('xyz','1 0 0') if a is not None else '1 0 0',sep=' '); axis/=np.linalg.norm(axis)
                self.joints.append((p,c,j,origin(j),axis)); known.add(c); pending.remove(j)
                if j.get('type')!='fixed' and j.find('mimic') is None: self.required.append(j.get('name'))
        self.visuals=[]
        for l in root.findall('link'):
            for v in l.findall('visual'):
                g=v.find('geometry')[0]
                if g.tag not in ('mesh','box'): raise ValueError('Unsupported visual '+g.tag)
                self.visuals.append((l.get('name'),origin(v),g))
    def transforms(self,state):
        F={self.root:np.eye(4)}
        for p,c,j,T,a in self.joints:
            typ=j.get('type'); M=np.eye(4)
            if typ!='fixed':
                mimic=j.find('mimic'); x=state[j.get('name')] if mimic is None else state[mimic.get('joint')]*float(mimic.get('multiplier','1'))+float(mimic.get('offset','0'))
                if typ=='revolute': M[:3,:3]=Rotation.from_rotvec(a*x).as_matrix()
                elif typ=='prismatic': M[:3,3]=a*x
                else: raise ValueError('Unsupported joint '+typ)
            F[c]=F[p]@T@M
        return F

class FrozenPreview(TrajectoryVisualizer):
    """Export exactly the frozen plan and animate stage 0 visual meshes only."""
    def __init__(self, limits=None):
        super().__init__(limits=limits); self.declare_parameter('output','frozen_trajectory.npz')
        self.path=Path(self.get_parameter('urdf').value); self.tree=VisualTree(self.path)
        self.full_state=None; self.frozen=None
        self.mesh_pub=self.create_publisher(MarkerArray,'/grasp/pregrasp_mesh_preview',1)
        self.moving={self.tree.root:False}
        for p,c,j,T,a in self.tree.joints: self.moving[c]=self.moving[p] or j.get('name') in self.model.names
    def on_joints(self,msg):
        super().on_joints(msg)
        d=dict(zip(msg.name,msg.position))
        if all(n in d and np.isfinite(d[n]) for n in self.tree.required): self.full_state=(msg.header.stamp,d,time.monotonic())
    def freeze(self):
        if self.full_state is None or time.monotonic()-self.full_state[2]>.3: return
        super().freeze()
        if self.plan is None: return
        stamp,d,_=self.full_state; q0=self.plan.q[0]
        if np.max(np.abs(q0-np.array([d[n] for n in self.model.names])))>.001:
            self.plan=None; return
        self.frozen={n:float(d[n]) for n in self.tree.required}; self.frozen.update(zip(self.model.names,q0))
        p=self.plan; output=Path(self.get_parameter('output').value).resolve(); tmp=output.with_suffix('.tmp')
        # Bind file to the actual model and both arms' frozen configuration.
        with tmp.open('wb') as f:
            np.savez_compressed(f,time=p.time,q=p.q,tcp=p.tcp,stage=p.stage,joint_names=np.array(self.model.names),state_names=np.array(list(self.frozen)),state_values=np.array(list(self.frozen.values())),urdf_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),created_unix=time.time(),base=self.base,tip=self.tip,motion_limits=np.array(self.limits.values))
        os.replace(tmp,output); digest=hashlib.sha256(output.read_bytes()).hexdigest()
        self.get_logger().info(f'Frozen file: {output}\nSHA256: {digest}\nReview full moving geometry for stage 0 ONLY. Not collision certified.')
    def update(self):
        super().update()
        if self.plan is None or self.frozen is None: return
        p=self.plan; ids=np.flatnonzero(p.stage==0); duration=p.time[ids[-1]]
        elapsed=min(duration,(time.monotonic()-self.start)%(duration/self.limits.speed_scale+1.0)*self.limits.speed_scale)
        i=min(ids[-1],int(np.searchsorted(p.time,elapsed)))
        F=self.tree.transforms({**self.frozen,**dict(zip(self.model.names,p.q[i]))}); B=np.linalg.inv(F[self.base]); markers=[]
        for k,(link,T,g) in enumerate(self.tree.visuals):
            if not self.moving[link]: continue
            A=B@F[link]@T; m=self.marker(k,Marker.MESH_RESOURCE if g.tag=='mesh' else Marker.CUBE,(.3,.8,1.,.65),1.)
            m.ns='pregrasp_visual'; m.pose.position=self.point(A[:3,3]); quat=Rotation.from_matrix(A[:3,:3]).as_quat(); m.pose.orientation.x,m.pose.orientation.y,m.pose.orientation.z,m.pose.orientation.w=map(float,quat)
            if g.tag=='mesh': m.mesh_resource=g.get('filename'); m.mesh_use_embedded_materials=False; s=np.fromstring(g.get('scale','1 1 1'),sep=' ')
            else: s=np.fromstring(g.get('size'),sep=' ')
            m.scale.x,m.scale.y,m.scale.z=map(float,s); markers.append(m)
        self.mesh_pub.publish(MarkerArray(markers=markers))

def main():
    rclpy.init(); node=None
    try: node=FrozenPreview(); rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        if node is not None: node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
if __name__=='__main__': main()
