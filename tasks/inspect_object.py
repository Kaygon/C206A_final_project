"""Arm B top-down object inspection. Plan, RViz preview, supervised replay.
Run from repository root. The calibrated camera is the planned tip, with TCP IK.
Unchecked plans are preview-only.
"""
import argparse
import hashlib
import json
import time
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

CAM = 'arm_b_wrist_camera_left_camera_frame_optical'
PREFIX = 'sb_shoulder45_bimanual_'
BASE = 'arm_b_base'


class CalibratedCameraModel:
    """Expose a camera-tip model while solving IK with the existing TCP model."""
    def __init__(self, tcp_model, T_tcp_camera):
        self.tcp_model = tcp_model
        self.T_tcp_camera = np.asarray(T_tcp_camera, float)
        self.T_camera_tcp = np.linalg.inv(self.T_tcp_camera)
        self.names = tcp_model.names
        self.lower, self.upper = tcp_model.lower, tcp_model.upper

    def fk(self, q):
        return self.tcp_model.fk(q) @ self.T_tcp_camera

    def solve(self, target, seed):
        rc, q, _ = self.tcp_model.solve(target @ self.T_camera_tcp, seed)
        actual = self.fk(q)
        p = np.linalg.norm(actual[:3, 3] - target[:3, 3])
        r = Rotation.from_matrix(target[:3, :3] @ actual[:3, :3].T).magnitude()
        return rc, q, (p, r)


def tf_matrix(buf, parent, child):
    from rclpy.time import Time
    tf = buf.lookup_transform(parent, child, Time()).transform
    T = np.eye(4)
    T[:3, 3] = [tf.translation.x, tf.translation.y, tf.translation.z]
    T[:3, :3] = Rotation.from_quat([tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w]).as_matrix()
    return T


def project(points, T_wc, K, width, height):
    """Project world points into a rectified left optical image."""
    p = (points - T_wc[:3, 3]) @ T_wc[:3, :3]
    if np.any(p[:, 2] <= 0):
        return None
    uv = p @ K.T
    uv = uv[:, :2] / uv[:, 2:3]
    lo, hi = uv.min(0), uv.max(0)
    size = np.array([width, height], float)
    return dict(fractions=(hi-lo)/size, lo=lo/size, hi=hi/size,
                min_depth=float(p[:,2].min()))


def candidates(points, K, width, height, min_fill=.4, min_distance=.17,
               max_distance=.45, margin=.08):
    """One best distance per yaw; all points must stay within image margins."""
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points)<3 or not np.isfinite(points).all():
        raise ValueError('Expected finite object XYZ')
    if not (0<min_fill<1-2*margin and 0<margin<.5 and 0<min_distance<=max_distance):
        raise ValueError('Invalid framing constraints')
    ztop = float(points[:,2].max())
    results=[]; best_possible=0.
    for yaw in np.deg2rad(np.arange(0,360,15)):
        x=np.array([np.cos(yaw),np.sin(yaw),0.]); z=np.array([0.,0.,-1.])
        R=np.column_stack((x,np.cross(z,x),z))
        local=points@R
        center=(local.min(0)+local.max(0))/2
        center_world=R@center
        best=None
        # Include both endpoints even if the interval is not a multiple of 5 mm.
        for d in np.linspace(min_distance,max_distance,max(2,int(np.ceil((max_distance-min_distance)/.005))+1)):
            T=np.eye(4); T[:3,:3]=R; T[:2,3]=center_world[:2]; T[2,3]=ztop+d
            m=project(points,T,K,width,height)
            if m is None or np.any(m['lo']<margin) or np.any(m['hi']>1-margin): continue
            best_possible=max(best_possible,float(m['fractions'].min()))
            if m['fractions'].min()<min_fill: continue
            # Prefer about 50% of each axis, then generous working distance.
            score=float(np.linalg.norm(m['fractions']-.50))
            if best is None or (score,-d)<(best['score'],-best['distance']):
                best=dict(T=T,metrics=m,distance=float(d),yaw=float(yaw),score=score)
        if best is not None: results.append(best)
    return sorted(results,key=lambda r:r['score']), best_possible


def read_cloud(path):
    with np.load(path,allow_pickle=False) as f:
        if str(f['map_frame'])!='world': raise ValueError(f'{path}: expected world frame')
        p=np.asarray(f['xyz'],float)
        plane=np.asarray(f['plane'],float) if 'plane' in f else None
    if p.ndim!=2 or p.shape[1]!=3 or not len(p) or not np.isfinite(p).all():
        raise ValueError(f'{path}: invalid cloud')
    return p,plane


def snapshot(node, controller):
    import rclpy
    deadline=time.monotonic()+4
    last=None
    while rclpy.ok() and time.monotonic()<deadline:
        rclpy.spin_once(node,timeout_sec=.05)
        try:
            state={}
            for arm in ('arm_a','arm_b'):
                q,g=controller.snapshot(arm)
                state.update({PREFIX+arm+'_joint'+str(i):float(v) for i,v in enumerate(q)})
                state[PREFIX+arm+'_gripper_width_joint']=float(g)
            if not all(np.isfinite(list(state.values()))): raise RuntimeError('Nonfinite joint feedback')
            return state
        except RuntimeError as e: last=e
    raise RuntimeError(f'No fresh robot feedback: {last}')


def check_state(a,b):
    for n in a:
        if abs(a[n]-b[n])>(.01 if 'gripper_width' in n else .003):
            raise RuntimeError('Robot moved during planning: '+n)


def plan(a):
    import rclpy, yaml
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo
    from tf2_ros import Buffer, TransformListener
    from control.remaining_controller import RemainingController
    from motion_planning.robot_kinematics import RobotKinematics, errors
    from motion_planning.trajectory_planner import TrajectoryPlanner, Trajectory
    from motion_planning.motion_limits import MotionLimits
    points,plane=read_cloud(a.clusters/f'object_{a.object_id:02d}.npz')
    obstacles = None
    if not a.skip_collision_check:
        if a.obstacles is None:
            raise ValueError('Provide --obstacles or use --skip-collision-check for preview-only planning')
        obstacles,_ = read_cloud(a.obstacles)
    if plane is None or plane.shape!=(4,) or not np.isfinite(plane).all() or not np.isclose(np.linalg.norm(plane[:3]),1) or plane[2]<.9:
        raise ValueError('Expected normalized upward object floor plane')
    if a.out.exists(): raise FileExistsError(f'{a.out} exists; choose new --out')
    if a.min_distance<.17 or not .03<=a.hover<=.15:
        raise ValueError('Initial inspection prototype requires >=0.17 m camera standoff and 0.03–0.15 m hover')
    with open(a.config) as f: cfg=yaml.safe_load(f)['arms']
    limits=MotionLimits(.15,.30,.5)
    tcp_model=RobotKinematics(a.urdf,BASE,'arm_b_tcp')
    tool_model=RobotKinematics(a.urdf,BASE,'arm_b_tool0')
    if tcp_model.names != tool_model.names:
        raise ValueError('Tool0 and TCP joint names differ')
    limits.check_urdf(a.urdf,tcp_model.names)
    rclpy.init(); node=Node('inspect_object_plan')
    try:
        c=RemainingController(node,cfg,{})
        buf=Buffer(); listener=TransformListener(buf,node)
        # Wait for discovery before picking the rectified RGB CameraInfo topic.
        until=time.monotonic()+2
        while time.monotonic()<until: rclpy.spin_once(node,timeout_sec=.05)
        topics=[n for n,types in node.get_topic_names_and_types() if n.startswith('/arm_b_wrist_camera/') and 'sensor_msgs/msg/CameraInfo' in types and '/rgb/' in n and '/rect/' in n]
        topic=a.camera_info_topic
        if not topic:
            preferred='/arm_b_wrist_camera/zed_node/rgb/color/rect/image/camera_info'
            if preferred in topics: topic=preferred
            elif len(topics)==1: topic=topics[0]
            else: raise RuntimeError(f'Cannot choose rectified RGB CameraInfo: {topics}; pass --camera-info-topic')
        got={}
        sub=node.create_subscription(CameraInfo,topic,lambda m:got.update(info=m),qos_profile_sensor_data)
        until=time.monotonic()+8
        while 'info' not in got and time.monotonic()<until: rclpy.spin_once(node,timeout_sec=.05)
        if 'info' not in got: raise RuntimeError('No CameraInfo on '+topic)
        info=got['info']; P=np.array(info.p).reshape(3,4); K=P[:,:3]
        if info.header.frame_id!=CAM or info.width<=0 or info.height<=0 or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0 or not np.allclose(K[2],[0,0,1]) or not np.allclose(P[:,3],0,atol=1e-6):
            raise ValueError(f'Expected rectified LEFT optical CameraInfo in {CAM}; got {info.header.frame_id}')
        if info.binning_x>1 or info.binning_y>1 or info.roi.x_offset or info.roi.y_offset:
            raise ValueError('Binned/cropped CameraInfo not supported by this prototype')
        node.destroy_subscription(sub)
        state=snapshot(node,c); q0=np.array([state[n] for n in tcp_model.names])
        T_tool_tcp=np.linalg.inv(tool_model.fk(q0)) @ tcp_model.fk(q0)
        T_tool_cam=tf_matrix(buf,'arm_b_tool0',CAM)
        T_tcp_cam=np.linalg.inv(T_tool_tcp) @ T_tool_cam
        model=CalibratedCameraModel(tcp_model,T_tcp_cam)
        planner=TrajectoryPlanner(model,limits.velocity,limits.acceleration)
        planner.check_q(q0)
        if any(state[PREFIX+arm+'_gripper_width_joint']<.95 for arm in ('arm_a','arm_b')):
            raise ValueError('Use empty, open grippers for inspection planning')
        W=tf_matrix(buf,'world',BASE); B=np.linalg.inv(W)
        T_live=tf_matrix(buf,'world',CAM)
        pe,re=errors(W@model.fk(q0),T_live)
        print(f'Calibrated camera FK vs live TF: {pe*1000:.4f} mm, {np.degrees(re):.4f} deg',flush=True)
        if pe>.005 or re>np.deg2rad(1):
            raise RuntimeError(f'Calibrated camera FK disagrees with TF: {pe*1000:.4f} mm, {np.degrees(re):.4f} deg')
        checker=None
        if not a.skip_collision_check:
            from motion_planning.sphere_collision_checker import SphereCollisionChecker
            checker=SphereCollisionChecker(a.urdf,model.names,margin=.015)
            if checker.world!='world': raise ValueError('Expected world-root URDF')
            pe,re=errors(checker.transforms(state)[BASE],W)
            if pe>.001 or re>np.deg2rad(.2): raise ValueError('Collision model base differs from live TF')
        else:
            print('Collision screening disabled: plan and preview only; physical replay blocked.',flush=True)
        views,best=candidates(points,K,info.width,info.height,a.min_fill,a.min_distance,a.max_distance)
        print(f'Image {info.width} x {info.height}; object extent {np.round(np.ptp(points,axis=0)*1000,1)} mm; best minimum-axis fill {100*best:.1f}%',flush=True)
        if not views: raise RuntimeError('No view satisfies framing and standoff. Do not reduce clearance blindly; review camera/gripper geometry or explicitly lower --min-fill.')
        seeds=[q0]
        for j in (3,5):
            for d in (-np.pi/2,np.pi/2,-np.pi,np.pi):
                seed=q0.copy(); seed[j]+=d
                if np.all(seed>=model.lower) and np.all(seed<=model.upper): seeds.append(seed)
        # First plan a high hover; then translate the camera vertically, orientation fixed.
        # Screen ALL stages against the observed environment, not just the selected object.
        floor=np.eye(4); n=plane[:3]; x=np.cross([0.,1.,0.],n); x/=np.linalg.norm(x)
        floor[:3,:3]=np.column_stack((x,np.cross(n,x),n)); floor[:3,3]=-plane[3]*n
        obs_base=None if obstacles is None else obstacles@B[:3,:3].T+B[:3,3]
        chosen=None; failures=[]
        for v in views:
            goal=v['T']; hover=goal.copy(); hover[2,3]+=a.hover
            solutions=[]
            for seed in seeds:
                try:
                    qh=planner.ik(B@hover,seed)
                    travel=float(np.max(np.abs(qh-q0)))
                    if travel<=np.deg2rad(120): solutions.append((travel,qh))
                except (ValueError,RuntimeError): continue
            for _,qh in sorted(solutions,key=lambda s:s[0])[:2]:
                try:
                    t0=planner.plan_joint_trajectory(q0,qh)
                    t1=planner.plan_cartesian_trajectory(t0.q[-1],B@goal,stage=1)
                    t=np.r_[t0.time,t1.time[1:]+t0.time[-1]]
                    q=np.concatenate((t0.q,t1.q[1:])); cam=np.concatenate((t0.tcp,t1.tcp[1:]))
                    # Sphere checker only tests clouds for stage 0; label both as 0 for screening.
                    screen=Trajectory(t,q,cam,np.zeros(len(t),int))
                    final=W@cam[-1]; m=project(points,final,K,info.width,info.height)
                    if m is None or np.any(m['fractions']<a.min_fill) or np.any(m['lo']<.08) or np.any(m['hi']>.92) or m['min_depth']<a.min_distance-.001:
                        raise ValueError('Actual FK view violates framing/standoff')
                    # Vertical approach is validated by the planner's sampled Cartesian checks.
                    if checker is not None:
                        heights,pairs,hits=checker.screen(screen,state,BASE,B@floor,obs_base)
                        if pairs or hits or any(h[0]<checker.margin for h in heights.values()):
                            raise ValueError(f'Sampled sphere screen rejected: pairs={len(pairs)}, observed-cloud hits={list(hits)}, floor links={[k[1] for k,h in heights.items() if h[0]<checker.margin]}')
                    chosen=(v,t,q,cam,len(t0.time)-1,m); break
                except (ValueError,RuntimeError) as e:
                    failures.append(str(e)); print('Rejected:',e,flush=True)
            if chosen is not None: break
        if chosen is None: raise RuntimeError('No feasible top-down trajectory found. '+('; '.join(failures[-3:]) if failures else 'No bounded hover IK.'))
        v,t,q,cam,split,m=chosen
        # Drain old callbacks and check that both arms have remained stationary.
        until=time.monotonic()+.6
        while time.monotonic()<until: rclpy.spin_once(node,timeout_sec=.05)
        check_state(state,snapshot(node,c))
        a.out.mkdir(parents=True)
        world_cam=W@cam
        f=a.out/'view_plan.npz'
        np.savez_compressed(f,time=t,q=q,camera=world_cam,split=split,joint_names=np.array(model.names),state_names=np.array(list(state)),state_values=np.array(list(state.values())),urdf_sha256=hashlib.sha256(Path(a.urdf).read_bytes()).hexdigest(),speed_scale=limits.speed_scale,created_unix=time.time(),collision_screened=checker is not None,T_tcp_camera=T_tcp_cam,obstacle_path=str(a.obstacles.resolve()) if checker is not None else "",obstacle_sha256=hashlib.sha256(a.obstacles.read_bytes()).hexdigest() if checker is not None else "",object_path=str((a.clusters/f'object_{a.object_id:02d}.npz').resolve()),object_sha256=hashlib.sha256((a.clusters/f'object_{a.object_id:02d}.npz').read_bytes()).hexdigest(),object_xyz=points,K=K,image_size=[info.width,info.height])
        report=dict(object_id=a.object_id, camera_world_xyz=world_cam[-1,:3,3].tolist(), image_fraction=m['fractions'].tolist(), image_bounds=[m['lo'].tolist(),m['hi'].tolist()], standoff_m=m['min_depth'], hover_m=a.hover, image_size=[info.width,info.height], trajectory_seconds=float(t[-1]/limits.speed_scale), camera_info_topic=topic, sampled_screen='passed; not safety certified' if checker is not None else 'skipped; preview only', camera_calibration='live tool0-to-camera TF with URDF tool0-to-TCP', obstacle_source=str(a.obstacles) if checker is not None else None, sha256=hashlib.sha256(f.read_bytes()).hexdigest())
        (a.out/'view_plan.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
        print('PLAN ONLY. No robot commands. ' + ('Collision screening skipped; physical replay blocked.' if checker is None else 'Preview full geometry and verify physical clearance before supervised replay.'))
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


def preview(a):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from visualization_msgs.msg import Marker, MarkerArray
    from geometry_msgs.msg import Point
    from motion_planning.frozen_preview import VisualTree
    with np.load(a.session/'view_plan.npz',allow_pickle=False) as f: data={k:f[k] for k in f.files}
    if str(data['urdf_sha256'])!=hashlib.sha256(Path(a.urdf).read_bytes()).hexdigest(): raise ValueError('URDF changed')
    tree=VisualTree(a.urdf); state=dict(zip(data['state_names'].tolist(),data['state_values'].tolist())); names=data['joint_names'].tolist()
    moving={tree.root:False}
    for p,c,j,_,_ in tree.joints: moving[c]=moving[p] or j.get('name') in names
    t,q,cam=data['time'],data['q'],data['camera']; start=time.monotonic()
    rclpy.init(); node=Node('inspect_object_preview')
    pub=node.create_publisher(MarkerArray,'/scouting/inspection_preview',QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL))
    def pt(p): return Point(x=float(p[0]),y=float(p[1]),z=float(p[2]))
    def marker(ns,i,typ,color):
        m=Marker(); m.header.frame_id='world'; m.header.stamp=node.get_clock().now().to_msg(); m.ns=ns; m.id=i; m.type=typ; m.action=Marker.ADD; m.pose.orientation.w=1.
        m.color.r,m.color.g,m.color.b,m.color.a=map(float,color); return m
    def tick():
        elapsed=min(((time.monotonic()-start)*a.speed)%(t[-1]+2),t[-1]); i=min(len(t)-1,int(np.searchsorted(t,elapsed)))
        F=tree.transforms({**state,**dict(zip(names,q[i]))}); ms=[]
        for k,(link,T,g) in enumerate(tree.visuals):
            if not moving[link]: continue
            A=F[link]@T; m=marker('inspection_arm_b',k,Marker.MESH_RESOURCE if g.tag=='mesh' else Marker.CUBE,(.15,.7,1.,.6)); m.pose.position=pt(A[:3,3]); m.pose.orientation.x,m.pose.orientation.y,m.pose.orientation.z,m.pose.orientation.w=map(float,Rotation.from_matrix(A[:3,:3]).as_quat())
            if g.tag=='mesh': m.mesh_resource=g.get('filename'); s=np.fromstring(g.get('scale','1 1 1'),sep=' ')
            else: s=np.fromstring(g.get('size'),sep=' ')
            m.scale.x,m.scale.y,m.scale.z=map(float,s); ms.append(m)
        m=marker('camera_path',0,Marker.LINE_STRIP,(1.,.6,.1,1.)); m.scale.x=.008; m.points=[pt(v) for v in cam[:,:3,3]]; ms.append(m)
        # Frustum at final inspection pose, extending to object top.
        C=cam[-1]; depth=C[2,3]-data['object_xyz'][:,2].max(); w,h=data['image_size']; K=data['K']; corners=np.array([[0,0,1],[w,0,1],[w,h,1],[0,h,1]],float)@np.linalg.inv(K).T*depth; world=corners@C[:3,:3].T+C[:3,3]
        m=marker('final_frustum',0,Marker.LINE_LIST,(.2,1.,.3,1.)); m.scale.x=.004; m.points=[pt(p) for v in world for p in (C[:3,3],v)]+[pt(p) for j in range(4) for p in (world[j],world[(j+1)%4])]; ms.append(m)
        pub.publish(MarkerArray(markers=ms))
    node.create_timer(.05,tick); print('MarkerArray: /scouting/inspection_preview (world). No motion.')
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


def execute(a):
    """Replay the exact reviewed samples, never regenerate a plan on execution."""
    import rclpy, yaml
    from rclpy.node import Node
    from rclpy.signals import SignalHandlerOptions
    from rclpy.time import Time
    from tf2_ros import Buffer, TransformListener
    from control.remaining_controller import RemainingController
    from tasks.full_place import gate
    from motion_planning.robot_kinematics import RobotKinematics, errors
    from motion_planning.motion_limits import MotionLimits
    from motion_planning.trajectory_planner import TrajectoryPlanner
    if not sys.stdin.isatty(): raise RuntimeError('Interactive terminal required')
    path=a.session/'view_plan.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=a.reviewed_sha256: raise ValueError('Reviewed plan digest differs')
    with np.load(path,allow_pickle=False) as f: d={k:f[k] for k in f.files}
    if not bool(d.get('collision_screened',False)):
        raise RuntimeError('Unchecked or legacy plan: preview only. Generate a screened plan before physical execution.')
    if str(d['urdf_sha256'])!=hashlib.sha256(Path(a.urdf).read_bytes()).hexdigest(): raise ValueError('URDF changed')
    for kind in ('object','obstacle'):
        if hashlib.sha256(Path(str(d[kind+'_path'])).read_bytes()).hexdigest()!=str(d[kind+'_sha256']): raise ValueError(kind+' data changed')
    age=time.time()-float(d['created_unix'])
    if not 0<=age<=1800: raise ValueError('Plan older than 30 min; regenerate and review')
    state=dict(zip(d['state_names'].tolist(),d['state_values'].tolist())); names=d['joint_names'].tolist()
    limits=MotionLimits(.15,.30,.5)
    if float(d['speed_scale'])!=limits.speed_scale: raise ValueError('Execution speed differs from reviewed plan')
    model=CalibratedCameraModel(RobotKinematics(a.urdf,BASE,'arm_b_tcp'),d['T_tcp_camera']); limits.check_urdf(a.urdf,model.names)
    if list(model.names)!=names: raise ValueError('Joint names changed')
    planner=TrajectoryPlanner(model,limits.velocity,limits.acceleration)
    t,q,cam=d['time'],d['q'],d['camera']; split=int(d['split'])
    if t.ndim!=1 or q.shape!=(len(t),6) or cam.shape!=(len(t),4,4) or not 0<split<len(t)-1 or not all(np.isfinite(x).all() for x in (t,q,cam)) or t[0]!=0 or np.any(np.diff(t)<=0): raise ValueError('Invalid saved trajectory')
    planner.check_q(q)
    if not np.allclose(q[0],[state[n] for n in names],atol=1e-8,rtol=0): raise ValueError('Plan start differs from frozen state')
    if np.max(np.abs(np.diff(q,axis=0)/np.diff(t)[:,None]))>limits.velocity*1.001: raise ValueError('Stored velocity exceeds cap')
    with open(a.config) as f: cfg=yaml.safe_load(f)['arms']
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO); node=Node('inspect_object_execute')
    try:
        c=RemainingController(node,cfg,state); c.max_rate=limits.execution_velocity
        buf=Buffer(); listener=TransformListener(buf,node)
        c.acquire(); check_state(state,snapshot(node,c))
        tf=buf.lookup_transform('world',CAM,Time()).transform
        T=np.eye(4); T[:3,3]=[tf.translation.x,tf.translation.y,tf.translation.z]; T[:3,:3]=Rotation.from_quat([tf.rotation.x,tf.rotation.y,tf.rotation.z,tf.rotation.w]).as_matrix()
        pe,re=errors(T,cam[0])
        if pe>.005 or re>np.deg2rad(1): raise RuntimeError('Live camera pose changed; replan')
        listener.unregister()  # no TF work in the control loop
        jaw=state[PREFIX+'arm_b_gripper_width_joint']
        for start,end,label,phrase in [(0,split,'move to overhead hover','HOVER'),(split,len(t)-1,'vertical camera descent','DESCEND')]:
            ts=(t[start:end+1]-t[start])/limits.speed_scale; qs=q[start:end+1]
            def curve(s):
                return np.array([np.interp(np.clip(s,0,ts[-1]),ts,qs[:,j]) for j in range(6)])
            c.set_start(qs[0],jaw); c.acquire()
            print(f'Reviewed {label}: {ts[-1]:.1f} s. Confirm unchanged scene, empty grippers, exclusive control, E-stop and full physical clearance.',flush=True)
            gate(node,phrase); c.acquire(); c.move(curve,float(ts[-1]))
            c.set_start(qs[-1],jaw); c.acquire()
        print('Inspection pose reached. No automatic grasp or return movement.',flush=True)
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('plan'); s.add_argument('--clusters',type=Path,required=True); s.add_argument('--object-id',type=int,required=True); s.add_argument('--obstacles',type=Path); s.add_argument('--skip-collision-check',action='store_true',help='Skip collision screening for read-only plan/preview; execute is blocked'); s.add_argument('--out',type=Path,required=True); s.add_argument('--config',default='config.yaml'); s.add_argument('--camera-info-topic'); s.add_argument('--min-fill',type=float,default=.40); s.add_argument('--min-distance',type=float,default=.17); s.add_argument('--max-distance',type=float,default=.45); s.add_argument('--hover',type=float,default=.06); s.add_argument('--urdf',default='urdf/cell_robotiq.urdf'); s.set_defaults(func=plan)
    s=sub.add_parser('preview'); s.add_argument('--session',type=Path,required=True); s.add_argument('--urdf',default='urdf/cell_robotiq.urdf'); s.add_argument('--speed',type=float,default=4.); s.set_defaults(func=preview)
    s=sub.add_parser('execute'); s.add_argument('--session',type=Path,required=True); s.add_argument('--reviewed-sha256',required=True); s.add_argument('--urdf',default='urdf/cell_robotiq.urdf'); s.add_argument('--config',default='config.yaml'); s.set_defaults(func=execute)
    a=p.parse_args()
    if a.cmd=='plan' and (a.object_id<1 or not all(np.isfinite([a.min_fill,a.min_distance,a.max_distance,a.hover]))): p.error('Invalid planning parameters')
    if a.cmd=='preview' and (not np.isfinite(a.speed) or a.speed<=0): p.error('Invalid speed')
    a.func(a)

if __name__=='__main__':main()
