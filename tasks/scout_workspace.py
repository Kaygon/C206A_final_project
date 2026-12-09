"""Four taught Arm B viewpoints; preview by default.
Reuse repository trajectory/controller/sphere screening and existing capture/floor modules.
Observed surfaces and approximate self-filtering do not certify free space.
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path
import subprocess
import numpy as np
from scipy.spatial.transform import Rotation
from perception.scout_map import transform_points, voxelize
from perception.fit_floor import write_ply

WRISTS = ('arm_a_wrist_camera', 'arm_b_wrist_camera')
BOUNDS = (0, 1.53035, 0, 1.711325, 0, 1.143)
PREFIX = 'sb_shoulder45_bimanual_'

# Measured joint positions, radians, in joint0...joint5 order. No wrapping.
SCOUT_CONFIGS = np.array([
    [-0.7409666776657104, -0.5100501179695129, -1.714918613433838, 0.5892344117164612, 1.221632957458496, -0.2491445541381836],
    [-0.7464344501495361, -0.5100770592689514, -1.7514375448226929, 0.3154008388519287, 1.5640912055969238, -1.2753791809082031],
    [-0.7134494185447693, -0.5872300267219543, -1.5510313510894775, -0.5051186084747314, 1.1940093040466309, -2.818535566329956],
    [-0.698266863822937, -0.5916461944580078, -1.8127039670944214, 0.006335161160677671, 0.6277546882629395, 1.9999514818191528],
])
TAUGHT_ARM_A = np.array([1.4932913780212402, 0.2753944993019104, 1.372941255569458, -0.2693139910697937, -2.250622510910034, 3.7957053184509277])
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
    for view in views:
        for camera in WRISTS:
            path=view/f'{camera}.npz'
            with np.load(path,allow_pickle=False) as f:
                if str(f['map_frame'])!='world' or 'state_names' not in f: raise ValueError(f'{path}: recapture with --with-joint-state in world')
                points=transform_points(f['xyz'],f['T_map_camera']); state=dict(zip(f['state_names'].tolist(),f['state_values'].tolist()))
            points=points[np.all((points>=low)&(points<=high),axis=1)]
            mask=robot_candidates(points,checker,state,a.robot_tolerance)
            raw.append(points); clean.append(points[~mask]); removed.append(points[mask]); sources.append(str(path))
            print(f'{path}: {len(points):,} cropped, {mask.sum():,} near robot (candidate only)')
    out.mkdir();
    for name,arrays in [('raw',raw),('environment',clean),('near_robot',removed)]:
        points=np.concatenate(arrays); centers,counts=voxelize(points,a.voxel)
        np.savez_compressed(out/f'{name}.npz',xyz=centers,counts=counts,map_frame='world',source_files=np.asarray(sources),voxel_size_m=a.voxel)
    call('perception.fit_floor','--input',out/'environment.npz','--out',out/'floor','--bounds',*a.bounds[:4],'--z-range',*a.z_range,'--threshold',a.threshold,'--spacing',a.voxel,'--max-tilt',a.max_tilt,'--iterations',2000)
    save_height(out/'floor.npz', out/'height.npz', a.resolution)
    print('Review raw, near_robot, environment and floor maps. Near-robot removal can hide adjacent real obstacles; height map is NOT a collision certificate.')


def scan(a):
    from motion_planning.robot_kinematics import RobotKinematics
    from motion_planning.trajectory_planner import TrajectoryPlanner
    from motion_planning.motion_limits import MotionLimits
    from motion_planning.sphere_collision_checker import SphereCollisionChecker
    root = Path(a.session)
    if root.exists(): raise FileExistsError('Choose a new session directory')
    initial = Path(a.initial_view)/'arm_b_wrist_camera.npz'
    with np.load(initial, allow_pickle=False) as f:
        if str(f['map_frame'])!='world': raise ValueError('Expected world frame')
        state = dict(zip(f['state_names'].tolist(), f['state_values'].tolist()))
        T = f['T_map_camera']; source = str(f['source_frame'])
    if not all(np.isfinite(list(state.values()))): raise ValueError('Invalid start state')
    arm_a = np.array([state[PREFIX+'arm_a_joint'+str(i)] for i in range(6)])
    if np.max(np.abs(arm_a-TAUGHT_ARM_A)) > .003:
        raise ValueError('Arm A differs from taught stationary configuration; restore and recapture')
    for arm, jaw in TAUGHT_JAWS.items():
        if abs(state[PREFIX+arm+'_gripper_width_joint']-jaw) > .01:
            raise ValueError('Gripper differs from taught configuration: '+arm)
    model = RobotKinematics(a.urdf,'arm_b_base','arm_b_tcp')
    cam = RobotKinematics(a.urdf,'arm_b_base','arm_b_wrist_camera_left_camera_frame_optical')
    if cam.names!=model.names: raise ValueError('Camera/TCP joint names differ')
    limits = MotionLimits(); limits.check_urdf(a.urdf,model.names)
    planner = TrajectoryPlanner(model,limits.velocity,limits.acceleration)
    checker = SphereCollisionChecker(a.urdf,model.names,margin=.01)
    if checker.world!='world': raise ValueError('Unexpected URDF root')
    W = checker.transforms(state)['arm_b_base']; B = np.linalg.inv(W)
    q = np.asarray([state[n] for n in model.names]); planner.check_q(q)
    regular = 'arm_b_wrist_camera_left_camera_frame'
    if source==regular:
        C=np.eye(4); C[:3,:3]=[[0,0,1],[-1,0,0],[0,-1,0]]; T=T@C
    elif source!=regular+'_optical': raise ValueError('Unexpected cloud frame '+source)
    predicted=W@cam.fk(q)
    if np.linalg.norm(T[:3,3]-predicted[:3,3])>.005 or Rotation.from_matrix(T[:3,:3]@predicted[:3,:3].T).magnitude()>np.deg2rad(1):
        raise ValueError('Saved TF and URDF camera FK disagree')
    with np.load(a.obstacles,allow_pickle=False) as f:
        if str(f['map_frame'])!='world': raise ValueError('Obstacle map must use world')
        pts=np.asarray(f['xyz'],float)
        expected={str((Path(a.initial_view)/f'{camera}.npz').resolve()) for camera in WRISTS}
        recorded={str(Path(x).resolve()) for x in f['source_files'].tolist()} if 'source_files' in f else set()
        if not expected.issubset(recorded): raise ValueError('Obstacle map must include the initial view; process that view first')
    if pts.ndim!=2 or pts.shape[1]!=3 or not len(pts) or not np.isfinite(pts).all(): raise ValueError('Invalid obstacle points')
    obj=pts@B[:3,:3].T+B[:3,3]; table=np.eye(4); table[2,3]=.0508; table=B@table
    plans=[]; digest=hashlib.sha256()
    for path in (Path(a.urdf), Path(a.obstacles), initial): digest.update(hashlib.sha256(path.read_bytes()).digest())
    digest.update(hashlib.sha256(Path(__file__).read_bytes()).digest())
    digest.update(np.asarray(limits.values,dtype='<f8').tobytes())
    digest.update(repr(sorted(state.items())).encode())
    for i,goal in enumerate(SCOUT_CONFIGS,1):
        planner.check_q(goal)
        T_goal=W@cam.fk(goal)
        x,y,z=T_goal[:3,3]
        delta=np.degrees(goal-q)
        print(f'View {i}: joint displacement (deg) {np.round(delta,1)}',flush=True)
        if np.max(np.abs(delta))>180:
            print('WARNING: >180 degree joint travel; review cable clearance and full motion. No angle wrapping.',flush=True)
        tr=planner.plan_joint_trajectory(q,goal)
        heights,pairs,objects=checker.screen(tr,state,'arm_b_base',table,obj)
        below={k:v for k,v in heights.items() if v[0]<checker.margin}
        if pairs or objects or below: raise RuntimeError(f'View {i}: sampled collision screen rejected: pairs={pairs}, cloud={objects}, plane={below}')
        digest.update(np.asarray(tr.q,dtype='<f8').tobytes()); digest.update(np.asarray(tr.time,dtype='<f8').tobytes())
        print(f'View {i}: ({x:.3f}, {y:.3f}, {z:.3f}), optical axis {np.round(T_goal[:3,2],3)}, {tr.time[-1]/limits.speed_scale:.1f} s; sampled screen passed',flush=True)
        plans.append(tr); q=goal
    token=digest.hexdigest(); print('Review digest:',token,flush=True)
    if not a.execute:
        root.mkdir(parents=True)
        for i,tr in enumerate(plans,1):
            np.savez_compressed(root/f'segment_{i:02d}.npz',q=tr.q,tcp=tr.tcp,time=tr.time,stage=tr.stage,map_frame='arm_b_base')
        print('Preview only; review full swept robot and physical clearance. No motion.'); return
    if a.reviewed_sha256!=token: raise ValueError('Reviewed digest missing or changed')
    if not sys.stdin.isatty(): raise RuntimeError('Interactive terminal required')
    import rclpy, yaml
    from rclpy.node import Node
    from rclpy.signals import SignalHandlerOptions
    from control.remaining_controller import RemainingController
    with open(a.config) as f: cfg=yaml.safe_load(f)['arms']
    root.mkdir(parents=True,exist_ok=False)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO); node=Node('scout_workspace')
    try:
        c=RemainingController(node,cfg,state); c.acquire()
        if input('Confirm exclusive control, reviewed swept paths, empty grippers, unchanged scene and E-stop. Type CAPTURE: ').strip()!='CAPTURE': return
        c.acquire()
        call('perception.scout_map','capture','--with-joint-state','--cameras',*WRISTS,'--out',root/'view_00')
        c.acquire(); jaw=state[PREFIX+'arm_b_gripper_width_joint']
        for i,tr in enumerate(plans,1):
            q0,q1=tr.q[0],tr.q[-1]; duration=float(tr.time[-1]/limits.speed_scale)
            def curve(t):
                u=float(np.clip(t/duration,0,1)); return q0+(3*u*u-2*u*u*u)*(q1-q0)
            c.set_start(q0,jaw); c.acquire()
            if input(f'Confirm no new obstacle in reviewed path. Type MOVE {i:02d}: ').strip()!=f'MOVE {i:02d}': return
            c.acquire(); c.move(curve,duration); c.set_start(q1,jaw); c.acquire()
            time.sleep(.5)
            call('perception.scout_map','capture','--with-joint-state','--cameras',*WRISTS,'--out',root/f'view_{i:02d}')
            c.acquire()
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
    print('Four-view scan complete; no automatic return.')
    process(a)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    for cmd in ('process','scan'):
        s=sub.add_parser(cmd); s.add_argument('--session',required=True); s.add_argument('--urdf',default='urdf/cell_robotiq.urdf')
        s.add_argument('--bounds',nargs=6,type=float,default=BOUNDS); s.add_argument('--z-range',nargs=2,type=float,default=(.025,.08))
        s.add_argument('--voxel',type=float,default=.005); s.add_argument('--robot-tolerance',type=float,default=.003)
        s.add_argument('--threshold',type=float,default=.008); s.add_argument('--max-tilt',type=float,default=12.); s.add_argument('--resolution',type=float,default=.01)
        if cmd=='process': s.add_argument('--views',nargs='+'); s.set_defaults(func=process)
        else:
            s.add_argument('--initial-view',required=True); s.add_argument('--obstacles',required=True)
            s.add_argument('--config',default='config.yaml')
            s.add_argument('--execute',action='store_true'); s.add_argument('--reviewed-sha256'); s.set_defaults(func=scan,views=None)
    a=p.parse_args(); a.func(a)

if __name__=='__main__': main()
