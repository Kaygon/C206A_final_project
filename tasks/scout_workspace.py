"""Supervised taught-pose replay and point-cloud reconstruction.
No autonomous path search or collision checker in replay.
Only use independently verified joint-space paths in an unchanged cell.
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path
import subprocess
import numpy as np
from perception.scout_map import transform_points, voxelize, voxelize_rgb
from perception.fit_floor import write_ply

WRISTS = ('arm_a_wrist_camera', 'arm_b_wrist_camera')
BOUNDS = (0, 1.53035, 0, 1.711325, 0, 1.143)
PREFIX = 'sb_shoulder45_bimanual_'

# Measured joint positions, radians, in joint0...joint5 order. No wrapping.
SCOUT_CONFIGS = np.array([
    [-0.7409666776657104, -0.5100501179695129, -1.714918613433838, 0.5892344117164612, 1.221632957458496, -0.2491445541381836],
    [-0.7464344501495361, -0.5100770592689514, -1.7514375448226929, 0.3154008388519287, 1.5640912055969238, -1.2753791809082031],
    [-0.7134494185447693, -0.5872300267219543, -1.5510313510894775, -0.5051186084747314, 1.1940093040466309, -2.818535566329956],
    [-0.698266863822937, -0.5916461944580078, -1.8127039670944214, 0.006335161160677671, 0.6277546882629395, -4.283233825360433],
])
TAUGHT_ARM_A = np.array([1.3775027990341187, 0.5094359517097473, 0.836430013179779, 0.38385623693466187, -1.5054523944854736, 1.804279088973999])
TAUGHT_JAWS = {'arm_a': 1.0, 'arm_b': 0.997467643195209}

def call(module,*args):
    subprocess.run([sys.executable,'-m',module,*map(str,args)],check=True)


def height_grid(xyz, plane, bounds, resolution):
    xyz=np.asarray(xyz,float); plane=np.asarray(plane,float)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite(xyz).all(): raise ValueError('Expected finite Nx3 points')
    if plane.shape!=(4,) or not np.isfinite(plane).all() or not np.isclose(np.linalg.norm(plane[:3]),1) or plane[2]<=0: raise ValueError('Expected normalized upward plane')
    xmin,xmax,ymin,ymax=map(float,bounds)
    if not np.isfinite([xmin,xmax,ymin,ymax,resolution]).all() or xmin>=xmax or ymin>=ymax or resolution<=0: raise ValueError('Invalid bounds/resolution')
    nx,ny=int(np.ceil((xmax-xmin)/resolution)),int(np.ceil((ymax-ymin)/resolution))
    if nx*ny>2_000_000: raise ValueError('Too many grid cells')
    xe=np.linspace(xmin,xmax,nx+1); ye=np.linspace(ymin,ymax,ny+1)
    keep=(xyz[:,0]>=xmin)&(xyz[:,0]<=xmax)&(xyz[:,1]>=ymin)&(xyz[:,1]<=ymax)
    p=xyz[keep]; zrel=(p@plane[:3]+plane[3])/plane[2]
    ix=np.clip(np.searchsorted(xe,p[:,0],side='right')-1,0,nx-1)
    iy=np.clip(np.searchsorted(ye,p[:,1],side='right')-1,0,ny-1)
    idx=iy*nx+ix
    count=np.bincount(idx,minlength=nx*ny).reshape(ny,nx)
    h=np.full(nx*ny,-np.inf); np.maximum.at(h,idx,zrel)
    h[count.ravel()==0]=np.nan; h=h.reshape(ny,nx)
    x=(xe[:-1]+xe[1:])/2; y=(ye[:-1]+ye[1:])/2
    X,Y=np.meshgrid(x,y); floor=-(plane[0]*X+plane[1]*Y+plane[3])/plane[2]
    return dict(x=x,y=y,x_edges=xe,y_edges=ye,z_floor=floor,height=h,counts=count,observed=count>0)


def save_height(floor, out, resolution):
    with np.load(floor, allow_pickle=False) as f:
        xyz, plane, bounds, frame = f['xyz'], f['plane'], f['bounds_xy'], str(f['map_frame'])
    g = height_grid(xyz, plane, bounds, resolution)
    X, Y = np.meshgrid(g['x'], g['y']); m = g['observed']; H = g['height']
    top = np.column_stack((X[m], Y[m], g['z_floor'][m] + H[m]))
    if not len(top): raise RuntimeError('No observed cells')
    np.savez_compressed(out, **g, xyz=top, map_frame=frame, plane=plane, bounds_xy=bounds)
    u = np.clip(H[m]/.25, 0, 1)
    write_ply(out.with_suffix('.ply'), top, np.column_stack((40+215*u,180-100*u,85+80*u)).astype(np.uint8))

def robot_candidates(points,checker,state,tolerance):
    """Diagnostic local AABB near-link mask, NOT exact mesh segmentation."""
    F=checker.transforms(state); mask=np.zeros(len(points),bool)
    for name,_,T,v in checker.parts:
        if not checker.moving[name]: continue
        A=F[name]@T
        # World broad phase then inverse-transform into collision-geometry frame.
        w=v@A[:3,:3].T+A[:3,3]; lo=w.min(0)-tolerance; hi=w.max(0)+tolerance
        ids=np.flatnonzero(~mask & np.all((points>=lo)&(points<=hi),axis=1))
        local=(points[ids]-A[:3,3])@A[:3,:3]
        mask[ids]=np.all((local>=v.min(0)-tolerance)&(local<=v.max(0)+tolerance),axis=1)
    return mask


def slice_floor_map(floor_path, out, max_height):
    """Keep measured points at or below a vertical height above the fitted floor.

    Full environment and floor maps remain untouched. Synthetic floor points
    stay separate from measured points and are never used to infer free space.
    """
    if not np.isfinite(max_height) or max_height <= 0:
        raise ValueError('Expected positive finite --max-height')
    with np.load(floor_path, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    xyz = data['xyz']
    plane = np.asarray(data['plane'], dtype=float)
    if (plane.shape != (4,) or not np.isfinite(plane).all()
            or not np.isclose(np.linalg.norm(plane[:3]), 1) or plane[2] <= 0):
        raise ValueError('Expected normalized upward fitted floor plane')
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError('Invalid measured cloud')
    h = (xyz @ plane[:3] + plane[3]) / plane[2]
    keep = h <= max_height
    if not keep.any():
        raise ValueError('Height cutoff leaves no measured points')
    sliced = dict(xyz=xyz[keep], height_above_floor=h[keep], plane=plane,
                  map_frame=data['map_frame'], bounds_xy=data['bounds_xy'],
                  max_height_m=max_height)
    if 'rgb' in data:
        if data['rgb'].shape != xyz.shape:
            raise ValueError('RGB and XYZ shape mismatch')
        sliced['rgb'] = data['rgb'][keep]
    np.savez_compressed(out/'environment_sliced.npz', **sliced)
    np.savez_compressed(out/'floor_sliced.npz', **sliced,
                        synthetic_floor_xyz=data['synthetic_floor_xyz'],
                        plane_threshold_m=data['plane_threshold_m'])
    print(f'Floor-relative slice: {keep.sum():,}/{len(xyz):,} measured points retained '
          f'(maximum height {max_height:.3f} m); {(~keep).sum():,} excluded above cutoff', flush=True)
    return out/'floor_sliced.npz'


def process(a):
    from motion_planning.collision_checker import CollisionChecker
    root=Path(a.session); out=root/'processed'
    if out.exists(): raise FileExistsError('processed exists; rename it before rerunning')
    views=[Path(x) for x in a.views] if a.views else sorted(root.glob('view_*'))
    if not views: raise ValueError('No views')
    names=[f'sb_shoulder45_bimanual_{arm}_joint{i}' for arm in ('arm_a','arm_b') for i in range(6)]
    checker=CollisionChecker(a.urdf,names)
    if checker.world!='world': raise ValueError('URDF root must match world')
    low,high=np.asarray(a.bounds).reshape(3,2).T
    if not np.isfinite([low,high]).all() or np.any(low>=high) or not np.isfinite(a.robot_tolerance) or a.robot_tolerance<0: raise ValueError('Invalid bounds/tolerance')
    raw=[]; clean=[]; removed=[]; sources=[]
    raw_rgb=[]; clean_rgb=[]; removed_rgb=[]
    cameras = tuple(getattr(a, 'cameras', None) or WRISTS)
    for view in views:
        for camera in cameras:
            path=view/f'{camera}.npz'
            with np.load(path,allow_pickle=False) as f:
                if str(f['map_frame'])!='world' or 'state_names' not in f: raise ValueError(f'{path}: recapture with --with-joint-state in world')
                points=transform_points(f['xyz'],f['T_map_camera']); state=dict(zip(f['state_names'].tolist(),f['state_values'].tolist()))
                rgb=f['rgb'] if 'rgb' in f else None
            keep=np.all((points>=low)&(points<=high),axis=1)
            points=points[keep]
            if rgb is not None: rgb=rgb[keep]
            mask=robot_candidates(points,checker,state,a.robot_tolerance)
            raw.append(points); clean.append(points[~mask]); removed.append(points[mask]); sources.append(str(path))
            raw_rgb.append(rgb)
            clean_rgb.append(None if rgb is None else rgb[~mask])
            removed_rgb.append(None if rgb is None else rgb[mask])
            print(f'{path}: {len(points):,} cropped, {mask.sum():,} near robot (candidate only)')
    out.mkdir(parents=True)
    for name,arrays,color_arrays in [('raw',raw,raw_rgb),('environment',clean,clean_rgb),('near_robot',removed,removed_rgb)]:
        points=np.concatenate(arrays)
        if any(c is not None for c in color_arrays) and not all(c is not None for c in color_arrays):
            raise ValueError('Do not mix colored and XYZ-only snapshots')
        colors=np.concatenate(color_arrays) if all(c is not None for c in color_arrays) else None
        centers,counts,rgb=voxelize_rgb(points,colors,a.voxel)
        np.savez_compressed(out/f'{name}.npz',xyz=centers,counts=counts,map_frame='world',source_files=np.asarray(sources),voxel_size_m=a.voxel,**({'rgb':rgb} if rgb is not None else {}))
    call('perception.fit_floor','--input',out/'environment.npz','--out',out/'floor','--bounds',*a.bounds[:4],'--z-range',*a.z_range,'--threshold',a.threshold,'--spacing',a.voxel,'--max-tilt',a.max_tilt,'--iterations',2000)
    sliced_floor = slice_floor_map(out/'floor.npz', out, a.max_height)
    save_height(sliced_floor, out/'height.npz', a.resolution)
    print('Review raw, near_robot, environment and floor maps. Near-robot removal can hide adjacent real obstacles; height map is NOT a collision certificate.')


def taught_route(q):
    """Choose the nearer endpoint; include the entire entry motion."""
    q = np.asarray(q, float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError('Expected six finite joint angles')
    distances = np.max(np.abs(SCOUT_CONFIGS[[0, -1]] - q), axis=1)
    return [0, 1, 2, 3] if distances[0] <= distances[1] else [3, 2, 1, 0]


def load_route(session, urdf):
    """Read the same saved entry and three transitions for preview and replay."""
    root = Path(session)
    with np.load(root/'route.npz', allow_pickle=False) as f:
        order = f['order'].tolist()
        state = dict(zip(f['state_names'].tolist(), f['state_values'].tolist()))
        names = f['joint_names'].tolist()
        if str(f['urdf_sha256']) != hashlib.sha256(Path(urdf).read_bytes()).hexdigest():
            raise ValueError('URDF changed; generate a new preview')
        if not np.array_equal(f['goals'], SCOUT_CONFIGS):
            raise ValueError('Taught poses changed; generate a new preview')
    expected = [PREFIX+'arm_b_joint'+str(i) for i in range(6)]
    if names != expected or not all(np.isfinite(list(state.values()))):
        raise ValueError('Invalid saved state or joint names')
    q0 = np.array([state[n] for n in names])
    if order != taught_route(q0):
        raise ValueError('Invalid route order')
    segments = []
    for i in order:
        with np.load(root/f'segment_to_pose_{i+1:02d}.npz', allow_pickle=False) as f:
            t,q,tcp = f['time'],f['q'],f['tcp']
        if (t.ndim != 1 or len(t)<2 or q.shape != (len(t),6)
                or tcp.shape != (len(t),4,4) or not all(np.isfinite(x).all() for x in (t,q,tcp))
                or t[0]!=0 or np.any(np.diff(t)<=0)
                or not np.allclose(q[0],q0,atol=1e-8,rtol=0)
                or not np.allclose(q[-1],SCOUT_CONFIGS[i],atol=1e-8,rtol=0)):
            raise ValueError(f'Invalid segment to pose {i+1}')
        u=t/t[-1]
        expected=q[0]+(3*u*u-2*u*u*u)[:,None]*(q[-1]-q[0])
        if not np.allclose(q,expected,atol=1e-8,rtol=0):
            raise ValueError('Saved segment differs from replay curve')
        segments.append((i,t,q,tcp)); q0=q[-1]
    return state,names,segments


def scan(a):
    from motion_planning.robot_kinematics import RobotKinematics
    from motion_planning.trajectory_planner import TrajectoryPlanner
    from motion_planning.motion_limits import MotionLimits

    root=Path(a.session)
    if root.exists():
        raise FileExistsError('Choose a new session directory')
    model=RobotKinematics(a.urdf,'arm_b_base','arm_b_tcp')
    limits=MotionLimits(speed_scale=1.0)
    limits.check_urdf(a.urdf,model.names)
    planner=TrajectoryPlanner(model,limits.velocity,limits.acceleration)
    for goal in SCOUT_CONFIGS:
        planner.check_q(goal)
    if not a.execute:
        if a.reviewed_session:
            raise ValueError('--reviewed-session is for execution only')
        call('perception.scout_map','capture','--with-joint-state',
             '--cameras',*WRISTS,'--out',root/'view_00')
        with np.load(root/'view_00'/'arm_b_wrist_camera.npz',allow_pickle=False) as f:
            state=dict(zip(f['state_names'].tolist(),f['state_values'].tolist()))
        if not all(np.isfinite(list(state.values()))):
            raise ValueError('Invalid start state')
        arm_a=np.array([state[PREFIX+'arm_a_joint'+str(i)] for i in range(6)])
        if a.current_arm_a:
            # Both cameras record a joint snapshot. Reject inconsistent captures.
            with np.load(root/'view_00'/'arm_a_wrist_camera.npz', allow_pickle=False) as f:
                other = dict(zip(f['state_names'].tolist(), f['state_values'].tolist()))
            keys = [PREFIX+'arm_a_joint'+str(i) for i in range(6)]
            other_q = np.array([other[n] for n in keys], dtype=float)
            if not np.isfinite(other_q).all() or np.max(np.abs(arm_a-other_q)) > .003:
                raise ValueError('Arm A snapshots disagree; keep Arm A stationary and preview again')
            model_a = RobotKinematics(a.urdf, 'arm_a_base', 'arm_a_tcp')
            if model_a.names != keys or np.any(arm_a < model_a.lower) or np.any(arm_a > model_a.upper):
                raise ValueError('Current Arm A pose violates URDF joint limits or naming')
            print('Arm A frozen for this preview (deg):', np.round(np.degrees(arm_a), 3).tolist(), flush=True)
            print('Difference from taught pose (deg):', np.round(np.degrees(arm_a-TAUGHT_ARM_A), 3).tolist(), flush=True)
            print('Review all Arm B swept paths against this Arm A pose. No collision certification.', flush=True)
        elif np.max(np.abs(arm_a-TAUGHT_ARM_A))>.003:
            raise ValueError('Arm A differs from taught stationary configuration')
        for arm,jaw in TAUGHT_JAWS.items():
            if abs(state[PREFIX+arm+'_gripper_width_joint']-jaw)>.01:
                raise ValueError('Gripper differs from taught configuration: '+arm)
        q=np.array([state[n] for n in model.names]); planner.check_q(q)
        order=taught_route(q)
        print('Taught pose order:',[i+1 for i in order],flush=True)
        for i in order:
            goal=SCOUT_CONFIGS[i]
            tr=planner.plan_joint_trajectory(q,goal)
            duration=float(tr.time[-1]/limits.speed_scale)
            print(f'Pose {i+1}: delta (deg) {np.round(np.degrees(goal-q),1)}, {duration:.1f} s',flush=True)
            if np.max(np.abs(goal-q))>np.pi:
                print('Large joint travel; verify full path and cable clearance.',flush=True)
            np.savez_compressed(root/f'segment_to_pose_{i+1:02d}.npz',q=tr.q,tcp=tr.tcp,time=tr.time/limits.speed_scale,stage=tr.stage,map_frame='arm_b_base')
            q=goal
        np.savez_compressed(root/'route.npz',order=order,state_names=list(state),state_values=list(state.values()),joint_names=model.names,goals=SCOUT_CONFIGS,urdf_sha256=hashlib.sha256(Path(a.urdf).read_bytes()).hexdigest())
        print('Preview only; no motion. Review all four segments including entry. No collision certification.',flush=True)
        return

    if a.current_arm_a:
        raise ValueError('--current-arm-a is preview-only; execution must use the reviewed snapshot')
    if not a.reviewed_session:
        raise ValueError('Provide --reviewed-session with the RViz-reviewed preview directory')
    state,names,segments=load_route(a.reviewed_session,a.urdf)
    if list(model.names)!=names:
        raise ValueError('Joint names differ from saved route')
    for i,t,q,tcp in segments:
        planner.check_q(q)
        # Exact extrema of the clamped two-endpoint cubic.
        delta=np.max(np.abs(q[-1]-q[0])); duration=float(t[-1])
        if (1.5*delta/duration>limits.execution_velocity+1e-9 or
                6*delta/duration**2>limits.execution_acceleration+1e-9):
            raise ValueError('Saved segment exceeds execution motion limits')
    if not sys.stdin.isatty():
        raise RuntimeError('Interactive terminal required')
    import rclpy,yaml
    from rclpy.node import Node
    from rclpy.signals import SignalHandlerOptions
    from control.remaining_controller import RemainingController
    with open(a.config) as f:
        cfg=yaml.safe_load(f)['arms']
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node=Node('scout_workspace')
    try:
        c=RemainingController(node,cfg,state)
        # Existing feedback check compares both arms and jaws to the preview state.
        c.acquire()
        if input('Confirm all four swept paths including entry have been verified, cell unchanged, exclusive control and E-stop ready. Type SCAN: ').strip()!='SCAN':
            print('Cancelled; no robot motion.')
            return
        c.acquire()
        jaw=state[PREFIX+'arm_b_gripper_width_joint']
        for capture_index,(i,t,q,tcp) in enumerate(segments):
            q0,q1=q[0],q[-1]; duration=float(t[-1])
            def curve(t):
                u=float(np.clip(t/duration,0,1))
                return q0+(3*u*u-2*u*u*u)*(q1-q0)
            c.set_start(q0,jaw); c.acquire()
            print(f'Moving to taught pose {i+1}',flush=True)
            c.move(curve,duration)
            c.set_start(q1,jaw); c.acquire()
            time.sleep(.5)
            call('perception.scout_map','capture','--with-joint-state',
                 '--cameras',*WRISTS,'--out',root/f'view_{capture_index:02d}')
            c.acquire()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if a.capture_only:
        print('Four observations saved. Capture only; no processing or automatic return.', flush=True)
        return
    print('Four observations captured; processing. No automatic return.',flush=True)
    process(a)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    for cmd in ('process','scan'):
        s=sub.add_parser(cmd); s.add_argument('--session',required=True); s.add_argument('--urdf',default='urdf/cell_robotiq.urdf')
        s.add_argument('--bounds',nargs=6,type=float,default=BOUNDS); s.add_argument('--z-range',nargs=2,type=float,default=(.025,.08))
        s.add_argument('--voxel',type=float,default=.005); s.add_argument('--robot-tolerance',type=float,default=.003)
        s.add_argument('--max-height', type=float, default=.40, help='Maximum vertical height (m) above fitted floor for object search and height map')
        s.add_argument('--threshold',type=float,default=.008); s.add_argument('--max-tilt',type=float,default=12.); s.add_argument('--resolution',type=float,default=.01)
        if cmd=='process':
            s.add_argument('--views',nargs='+'); s.add_argument('--cameras',nargs='+',choices=WRISTS); s.set_defaults(func=process)
        else:
            s.add_argument('--config',default='config.yaml')
            s.add_argument('--reviewed-session',help='Directory of the reviewed RViz preview')
            s.add_argument('--current-arm-a', action='store_true', help='Freeze current Arm A in a new read-only preview; review before replay')
            s.add_argument('--capture-only', action='store_true', help='Save captures without offline processing')
            s.add_argument('--execute',action='store_true'); s.set_defaults(func=scan,views=None)
    a=p.parse_args(); a.func(a)

if __name__=='__main__': main()
