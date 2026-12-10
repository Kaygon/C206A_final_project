"""Read-only multi-object inspection planning and RViz playback.
Requires the calibrated tasks.inspect_object module. No physical execution.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from tasks.inspect_object import (CAM, PREFIX, BASE, CalibratedCameraModel,
    tf_matrix, project, candidates, read_cloud, snapshot, check_state)


def choose_view(planner, q0, W, points, K, width, height, fill, a):
    """Find a hover and vertical approach starting at the previous planned state."""
    model=planner.model; B=np.linalg.inv(W)
    views,best=candidates(points,K,width,height,fill,a.min_distance,a.max_distance)
    print(f'Object extent {np.round(np.ptp(points,axis=0)*1000,1)} mm; best min-axis fill {best*100:.1f}%; requested {fill*100:.1f}%',flush=True)
    if not views:
        raise RuntimeError('No view meets framing at the permitted camera standoff')
    seeds=[q0.copy()]
    for j in (3,5):
        for d in (-np.pi/2,np.pi/2,-np.pi,np.pi):
            seed=q0.copy(); seed[j]+=d
            if np.all(seed>=model.lower) and np.all(seed<=model.upper): seeds.append(seed)
    failures=[]
    for v in views:
        goal=v['T']; hover=goal.copy(); hover[2,3]+=a.hover
        solutions=[]
        for seed in seeds:
            try:
                qh=planner.ik(B@hover,seed)
                travel=float(np.max(np.abs(qh-q0)))
                if travel<=np.deg2rad(120) and not any(np.allclose(qh,x[1],atol=1e-4,rtol=0) for x in solutions):
                    solutions.append((travel,qh))
            except (ValueError,RuntimeError): continue
        for _,qh in sorted(solutions,key=lambda s:s[0])[:2]:
            try:
                transfer=planner.plan_joint_trajectory(q0,qh)
                descent=planner.plan_cartesian_trajectory(transfer.q[-1],B@goal,stage=1)
                m=project(points,W@descent.tcp[-1],K,width,height)
                if m is None or np.any(m['fractions']<fill) or np.any(m['lo']<.08) or np.any(m['hi']>.92) or m['min_depth']<a.min_distance-.001:
                    raise ValueError('Actual FK view violates framing/standoff')
                return transfer,descent,m
            except (ValueError,RuntimeError) as e:
                failures.append(str(e))
    raise RuntimeError('No feasible hover/descent from preceding pose: '+('; '.join(failures[-3:]) if failures else 'no bounded hover IK'))


def select_next_target(remaining, tcp_world, order):
    """Choose by 3D TCP-to-cloud bounding-box center distance, in metres.

    Each entry carries its ID, cloud, and requested image fill together.
    Input order breaks exact distance ties. 'given' preserves CLI order.
    """
    distances = [float(np.linalg.norm((p.min(axis=0)+p.max(axis=0))/2 - tcp_world))
                 for _, p, _ in remaining]
    index = int(np.argmin(distances)) if order == 'nearest' else 0
    return index, distances


def build_sequence(planner,q0,W,clouds,K,width,height,a,speed_scale):
    """Join each new plan to the previous endpoint, not the live robot pose."""
    times=[]; joints=[]; cameras=[]; segments=[]; visits=[]
    def append(t,q,cam,label,object_id):
        t=np.asarray(t,float); q=np.asarray(q,float); cam=np.asarray(cam,float)
        if t.ndim!=1 or len(t)<2 or q.shape!=(len(t),6) or cam.shape!=(len(t),4,4) or not all(np.isfinite(x).all() for x in (t,q,cam)) or not np.isclose(t[0],0) or np.any(np.diff(t)<=0):
            raise ValueError('Invalid segment '+label)
        if times:
            if not np.allclose(joints[-1][-1],q[0],atol=1e-8,rtol=0) or not np.allclose(cameras[-1][-1],cam[0],atol=1e-8,rtol=0):
                raise ValueError('Discontinuous segment '+label)
        elif not np.allclose(q[0],q0,atol=1e-8,rtol=0): raise ValueError('First segment does not start at live joints')
        start=sum(len(x) for x in times)-1 if times else 0
        offset=times[-1][-1] if times else 0.
        skip=1 if times else 0
        times.append(t[skip:]+offset); joints.append(q[skip:]); cameras.append(cam[skip:])
        end=sum(len(x) for x in times)-1
        segments.append(dict(label=label,object_id=int(object_id),start_index=start,end_index=end,duration_s=float(t[-1]/speed_scale)))
        return end
    previous=q0.copy()
    remaining=list(zip(a.object_ids,clouds,a.min_fills))
    while remaining:
        # The camera is the IK tip, but the distance metric uses the actual gripper TCP.
        tcp_world=(W @ planner.model.tcp_model.fk(previous))[:3,3]
        index,distances=select_next_target(remaining,tcp_world,a.order)
        ranked=[dict(object_id=int(entry[0]),distance_m=dist) for entry,dist in zip(remaining,distances)]
        print('TCP world (m): '+str(np.round(tcp_world,4).tolist())+'; candidate distances (m): '+
              ', '.join(f"{r['object_id']}: {r['distance_m']:.4f}" for r in ranked),flush=True)
        oid,points,fill=remaining.pop(index)
        print(f'Planning object {oid} from '+('live initial joints' if not visits else 'previous retracted joints'),flush=True)
        transfer,descent,m=choose_view(planner,previous,W,points,K,width,height,fill,a)
        append(transfer.time,transfer.q,transfer.tcp,f'transfer_to_{oid}_hover',oid)
        stop=append(descent.time,descent.q,descent.tcp,f'descend_to_{oid}',oid)
        final=W@descent.tcp[-1]
        visits.append(dict(object_id=int(oid),sample_index=stop,camera_world_xyz=final[:3,3].tolist(),image_fraction=m['fractions'].tolist(),image_bounds=[m['lo'].tolist(),m['hi'].tolist()],standoff_m=m['min_depth'],requested_min_fill=float(fill),object_extent_mm=(np.ptp(points,axis=0)*1000).tolist(),selection_tcp_world_xyz=tcp_world.tolist(),selection_distances=ranked,selected_distance_m=distances[index]))
        if a.dwell>0:
            append(np.array([0.,a.dwell*speed_scale]),np.repeat(descent.q[-1:],2,axis=0),np.repeat(descent.tcp[-1:],2,axis=0),f'inspect_{oid}_hold',oid)
        if remaining:
            # Exact reversal of the checked Cartesian descent; no new IK branch.
            append(descent.time[-1]-descent.time[::-1],descent.q[::-1],descent.tcp[::-1],f'retract_from_{oid}',oid)
            previous=descent.q[0].copy()
        else: previous=descent.q[-1].copy()
    t=np.concatenate(times); q=np.concatenate(joints); cam=W@np.concatenate(cameras)
    planner.check_q(q)
    if np.any(np.diff(t)<=0) or np.max(np.abs(np.diff(q,axis=0)/np.diff(t)[:,None]))>planner.velocity*1.001:
        raise ValueError('Combined trajectory time or velocity validation failed')
    return t,q,cam,segments,visits


def plan(a):
    import rclpy, yaml
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo
    from tf2_ros import Buffer, TransformListener
    from control.remaining_controller import RemainingController
    from motion_planning.robot_kinematics import RobotKinematics, errors
    from motion_planning.trajectory_planner import TrajectoryPlanner
    from motion_planning.motion_limits import MotionLimits
    clouds=[]
    for object_id in a.object_ids:
        points,_=read_cloud(a.clusters/f'object_{object_id:02d}.npz')
        clouds.append(points)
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
        t,q,world_cam,segments,visits=build_sequence(planner,q0,W,clouds,K,info.width,info.height,a,limits.speed_scale)
        # Require a stationary initial configuration throughout read-only planning.
        until=time.monotonic()+.6
        while time.monotonic()<until: rclpy.spin_once(node,timeout_sec=.05)
        check_state(state,snapshot(node,c))
        a.out.mkdir(parents=True,exist_ok=False)
        order=[v['object_id'] for v in visits]
        tops={oid:float(p[:,2].max()) for oid,p in zip(a.object_ids,clouds)}
        f=a.out/'sequence_plan.npz'
        np.savez_compressed(f,time=t,q=q,camera=world_cam,joint_names=np.array(model.names),state_names=np.array(list(state)),state_values=np.array(list(state.values())),urdf_sha256=hashlib.sha256(Path(a.urdf).read_bytes()).hexdigest(),speed_scale=limits.speed_scale,collision_screened=False,object_ids=order,visit_indices=[v['sample_index'] for v in visits],object_tops=[tops[oid] for oid in order],K=K,image_size=[info.width,info.height])
        report=dict(object_order=order,requested_object_ids=a.object_ids,order_strategy=a.order,order_metric="3D gripper TCP to object bounding-box center",visits=visits,segments=segments,trajectory_seconds=float(t[-1]/limits.speed_scale),camera_info_topic=topic,hover_m=a.hover,dwell_seconds=a.dwell,sampled_screen='skipped; preview only',sha256=hashlib.sha256(f.read_bytes()).hexdigest())
        (a.out/'sequence_plan.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
        print('PLAN ONLY. No robot commands. Unchecked joint-space transfers are not guaranteed to maintain height or clearance.')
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
    with np.load(a.session/'sequence_plan.npz',allow_pickle=False) as f: data={k:f[k] for k in f.files}
    if str(data['urdf_sha256'])!=hashlib.sha256(Path(a.urdf).read_bytes()).hexdigest(): raise ValueError('URDF changed')
    tree=VisualTree(a.urdf); state=dict(zip(data['state_names'].tolist(),data['state_values'].tolist())); names=data['joint_names'].tolist()
    moving={tree.root:False}
    for p,c,j,_,_ in tree.joints: moving[c]=moving[p] or j.get('name') in names
    t,q,cam=data['time'],data['q'],data['camera']; start=time.monotonic()
    scale=float(data['speed_scale'])
    rclpy.init(); node=Node('inspect_object_preview')
    pub=node.create_publisher(MarkerArray,'/scouting/inspection_sequence_preview',QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL))
    def pt(p): return Point(x=float(p[0]),y=float(p[1]),z=float(p[2]))
    def marker(ns,i,typ,color):
        m=Marker(); m.header.frame_id='world'; m.header.stamp=node.get_clock().now().to_msg(); m.ns=ns; m.id=i; m.type=typ; m.action=Marker.ADD; m.pose.orientation.w=1.
        m.color.r,m.color.g,m.color.b,m.color.a=map(float,color); return m
    def tick():
        elapsed=min(((time.monotonic()-start)*a.speed*scale)%(t[-1]+2*scale),t[-1]); i=min(len(t)-1,int(np.searchsorted(t,elapsed)))
        F=tree.transforms({**state,**dict(zip(names,q[i]))}); ms=[]
        for k,(link,T,g) in enumerate(tree.visuals):
            if not moving[link]: continue
            A=F[link]@T; m=marker('inspection_arm_b',k,Marker.MESH_RESOURCE if g.tag=='mesh' else Marker.CUBE,(.15,.7,1.,.6)); m.pose.position=pt(A[:3,3]); m.pose.orientation.x,m.pose.orientation.y,m.pose.orientation.z,m.pose.orientation.w=map(float,Rotation.from_matrix(A[:3,:3]).as_quat())
            if g.tag=='mesh': m.mesh_resource=g.get('filename'); s=np.fromstring(g.get('scale','1 1 1'),sep=' ')
            else: s=np.fromstring(g.get('size'),sep=' ')
            m.scale.x,m.scale.y,m.scale.z=map(float,s); ms.append(m)
        m=marker('camera_path',0,Marker.LINE_STRIP,(1.,.6,.1,1.)); m.scale.x=.008; m.points=[pt(v) for v in cam[:,:3,3]]; ms.append(m)
        # Show both inspection frustums and numbered stops throughout playback.
        w,h=data['image_size']; K=data['K']
        for j,(oid,idx,ztop) in enumerate(zip(data['object_ids'],data['visit_indices'],data['object_tops'])):
            C=cam[idx]; depth=C[2,3]-ztop
            corners=np.array([[0,0,1],[w,0,1],[w,h,1],[0,h,1]],float)@np.linalg.inv(K).T*depth
            world=corners@C[:3,:3].T+C[:3,3]
            color=(.2,1.,.3,1.) if j==0 else (1.,.6,.15,1.)
            m=marker('inspection_frustums',j,Marker.LINE_LIST,color); m.scale.x=.004
            m.points=[pt(p) for v in world for p in (C[:3,3],v)]+[pt(p) for k in range(4) for p in (world[k],world[(k+1)%4])]; ms.append(m)
            m=marker('inspection_stops',j,Marker.TEXT_VIEW_FACING,color); m.scale.z=.035; m.pose.position=pt(C[:3,3]+[0,0,.035]); m.text=f'Object {oid}'; ms.append(m)
        pub.publish(MarkerArray(markers=ms))
    node.create_timer(.05,tick); print('MarkerArray: /scouting/inspection_sequence_preview (world). No motion.')
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('plan'); s.add_argument('--clusters',type=Path,required=True); s.add_argument('--object-ids',type=int,nargs='+',required=True); s.add_argument('--min-fills',type=float,nargs='+',required=True); s.add_argument('--order',choices=['nearest','given'],default='nearest',help='Nearest unvisited object by world-frame gripper TCP to bounding-box center; given preserves CLI order'); s.add_argument('--out',type=Path,required=True); s.add_argument('--config',default='config.yaml'); s.add_argument('--camera-info-topic'); s.add_argument('--min-distance',type=float,default=.17); s.add_argument('--max-distance',type=float,default=.45); s.add_argument('--hover',type=float,default=.06); s.add_argument('--dwell',type=float,default=2.); s.add_argument('--urdf',default='urdf/cell_robotiq.urdf'); s.set_defaults(func=plan)
    s=sub.add_parser('preview'); s.add_argument('--session',type=Path,required=True); s.add_argument('--urdf',default='urdf/cell_robotiq.urdf'); s.add_argument('--speed',type=float,default=4.); s.set_defaults(func=preview)
    a=p.parse_args()
    if a.cmd=='plan':
        if len(a.object_ids)!=len(a.min_fills) or len(a.object_ids)<2 or min(a.object_ids)<1 or len(set(a.object_ids))!=len(a.object_ids): p.error('Provide distinct object IDs and one minimum fill per ID')
        if not np.isfinite([*a.min_fills,a.min_distance,a.max_distance,a.hover,a.dwell]).all() or not all(0<x<.84 for x in a.min_fills) or not .17<=a.min_distance<=a.max_distance or not .03<=a.hover<=.15 or not 0<=a.dwell<=30: p.error('Invalid inspection parameters')
    if a.cmd=='preview' and (not np.isfinite(a.speed) or a.speed<=0): p.error('Invalid speed')
    a.func(a)

if __name__=='__main__': main()
