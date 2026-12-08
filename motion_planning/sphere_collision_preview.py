"""Freeze and screen a live trajectory; publish only RViz preview markers."""
from collections import deque
import time
import numpy as np
import rclpy
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from visualization_msgs.msg import MarkerArray, Marker
from tf2_ros import TransformException
from .trajectory_visualizer import TrajectoryVisualizer
from .robot_kinematics import pose_matrix, errors
from .sphere_collision_checker import SphereCollisionChecker


def key(header):
    return (header.stamp.sec,header.stamp.nanosec)


class SphereCollisionPreview(TrajectoryVisualizer):
    """Use matching table, cloud and waypoint capture; freeze both arms' state.

    Only checks a hypothetical trajectory with measured jaw positions fixed.
    Stage 0 is the first pre-grasp screening target; later stages are diagnostic.
    No hardware commands or authorization for execution are generated.
    """
    def __init__(self):
        super().__init__()
        self.declare_parameter('collision_margin_mm',5.0)
        self.declare_parameter('sphere_radius_mm',35.0)
        self.declare_parameter('finger_radius_mm',12.0)
        self.declare_parameter('sphere_max_depth',7)
        self.checker=SphereCollisionChecker(self.get_parameter('urdf').value,self.model.names,self.get_parameter('collision_margin_mm').value/1000,self.get_parameter('sphere_radius_mm').value/1000,self.get_parameter('finger_radius_mm').value/1000,self.get_parameter('sphere_max_depth').value)
        self.sphere_pub=self.create_publisher(MarkerArray,'/grasp/collision_spheres',1)
        self.frozen_state=None
        self.get_logger().info(f'Fine spheres: {sum(len(c.radii) for c in self.checker.covers)}')
        self.full=deque(maxlen=100); self.tables={}; self.clouds={}
        self.create_subscription(MarkerArray,'/grasp/markers',self.on_table,10)
        self.create_subscription(PointCloud2,'/grasp/object_cloud',self.on_cloud,qos_profile_sensor_data)
        self.get_logger().info(f'{len(self.checker.parts)} shapes, {len(self.checker.pairs)} pairs; {len(self.checker.exclusions)} excluded link pairs; {len(self.checker.omitted)} padded meshes omitted')
        self.get_logger().info('Excluded pairs: '+str(sorted(self.checker.exclusions)))

    def update(self):
        """Animate fine spheres using the same frozen trajectory as the skeleton."""
        super().update()
        if self.plan is None or self.frozen_state is None: return
        p=self.plan; elapsed=(time.monotonic()-self.start)%(p.time[-1]+1.0)
        idx=min(len(p.time)-1,int(np.searchsorted(p.time,elapsed)))
        state={**self.frozen_state,**dict(zip(self.checker.names,p.q[idx]))}
        B=np.linalg.inv(self.checker.transforms(state)[self.base]); markers=[]
        for (name,_,_,_),cover,(C,_) in zip(self.checker.parts,self.checker.covers,self.checker.world_spheres(state)):
            if not self.checker.moving[name]: continue
            for c,r in zip(C,cover.radii):
                m=self.marker(len(markers),Marker.SPHERE,(.15,.7,1.,.22),2*float(r)); m.ns='collision_spheres'
                c=B[:3,:3]@c+B[:3,3]; m.pose.position=self.point(c); markers.append(m)
        self.sphere_pub.publish(MarkerArray(markers=markers))

    def on_joints(self,msg):
        super().on_joints(msg)
        if len(msg.name)==len(msg.position) and np.isfinite(msg.position).all():
            self.full.append((Time.from_msg(msg.header.stamp),dict(zip(msg.name,msg.position))))

    @staticmethod
    def store(d,k,v):
        d[k]=v
        while len(d)>12: del d[next(iter(d))]

    def on_table(self,msg):
        tables=[m for m in msg.markers if m.ns=='estimated_table' and m.action==Marker.ADD and m.type==Marker.CUBE]
        if len(tables)==1: self.store(self.tables,key(tables[0].header),tables[0])
        elif any(m.action==Marker.DELETEALL for m in msg.markers): self.tables.clear()

    def on_cloud(self,msg):
        self.store(self.clouds,key(msg.header),msg)

    def freeze(self):
        if self.target is None: return
        msg=self.target; stamp=Time.from_msg(msg.header.stamp); now=self.get_clock().now().nanoseconds; k=key(msg.header)
        if stamp.nanoseconds==0 or not 0<=(now-stamp.nanoseconds)/1e9<=5 or stamp.nanoseconds==self.last_key: return
        if k not in self.tables or k not in self.clouds: return
        table=self.tables[k]; cloud=self.clouds[k]
        if table.header.frame_id!=cloud.header.frame_id: return
        try: ct=self.buffer.lookup_transform(self.base,table.header.frame_id,stamp).transform
        except TransformException: return
        for jt,state in reversed(self.full):
            if jt.nanoseconds==0 or not 0<=(now-jt.nanoseconds)/1e9<=.5: continue
            try: tr=self.buffer.lookup_transform(self.base,self.tip,jt).transform
            except TransformException: continue
            break
        else: return
        self.last_key=stamp.nanoseconds
        try:
            q=np.array([state[n] for n in self.model.names]); ep,er=errors(self.model.fk(q),pose_matrix(tr.translation,tr.rotation))
            if ep>.001 or er>np.deg2rad(.2): raise ValueError('FK/TF mismatch')
            # Independently cross-check whole-tree FK at measured state.
            F=self.checker.transforms(state); ep,er=errors(np.linalg.inv(F[self.base])@F[self.tip],self.model.fk(q))
            if ep>.001 or er>np.deg2rad(.2): raise ValueError('Collision FK disagrees with KDL')
            T=pose_matrix(ct.translation,ct.rotation); P=T@pose_matrix(table.pose.position,table.pose.orientation)
            P[:3,3]+=P[:3,2]*table.scale.z/2
            raw=point_cloud2.read_points_numpy(cloud,field_names=['x','y','z'],skip_nans=True).reshape(-1,3)
            obj=raw@T[:3,:3].T+T[:3,3]
            plan=self.planner.plan(q,[pose_matrix(p.position,p.orientation) for p in msg.poses])
            heights,warnings,objects=self.checker.screen(plan,state,self.base,P,obj)
            margin=self.checker.margin
            for stage in range(3):
                hs=[(h,t,n) for (s,n),(h,t) in heights.items() if s==stage]
                h,t,n=min(hs); ws=[(a,b,t) for (s,a,b),t in warnings.items() if s==stage]
                self.get_logger().info(f'Stage {stage}: min plane bound={h*1000:.2f} mm ({n}, t={t:.2f}s); {len(ws)} possible link-pair conflicts')
                for a,b,t in ws: self.get_logger().warn(f'Stage {stage}: {a} vs {b}, first near/overlap t={t:.2f}s')
                for h,t,n in hs:
                    if h<=margin: self.get_logger().warn(f'Stage {stage}: plane proximity {n}: {h*1000:.2f} mm at {t:.2f}s')
            for n,t in objects.items(): self.get_logger().warn(f'Pre-grasp: {n} spheres near segmented points at {t:.2f}s')
            flag=bool(objects) or any(s==0 for s,_,_ in warnings) or any(s==0 and h<=margin for (s,_),(h,_) in heights.items())
            self.get_logger().info('PRE-GRASP SCREEN: '+('POTENTIAL CONFLICTS — review required' if flag else 'NO FLAGGED MODELED PROXIMITY — NOT execution clearance'))
            self.get_logger().info('Jaw positions frozen; object contact/lift not modeled; missing geometry and unsampled collisions possible. Preview only.')
            self.frozen_state=state.copy(); self.plan=plan; self.start=time.monotonic()
        except Exception as exc:
            self.get_logger().warn(f'Screen unavailable: {type(exc).__name__}: {exc}')


def main():
    rclpy.init(); node=None
    try:
        node=SphereCollisionPreview(); rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        if node is not None: node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__=='__main__': main()
