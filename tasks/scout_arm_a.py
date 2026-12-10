"""Arm A-only taught scouting; Arm B is read-only for stationary-state checks.

Teach four configurations on the physical Arm A; never reuse Arm B joint angles.
Preview and explicitly review the full swept route before replay. No automatic
collision checking or gripper commands. RGB/XYZ and world TF are captured from
Arm A's wrist only, while stationary at each stop.
"""
import argparse
import hashlib
import sys
import time
import tempfile
from pathlib import Path
import numpy as np
from tasks.scout_workspace import call, PREFIX

CAMERA = 'arm_a_wrist_camera'

def validate_goals(goals):
    goals = np.asarray(goals, dtype=float)
    if goals.shape != (4, 6) or not np.isfinite(goals).all():
        raise ValueError('Expected four finite Arm A joint configurations (radians)')
    if len(np.unique(goals, axis=0)) != 4:
        raise ValueError('Teach four distinct Arm A poses')
    return goals

def teach(a):
    from motion_planning.robot_kinematics import RobotKinematics
    from motion_planning.trajectory_planner import TrajectoryPlanner
    from motion_planning.motion_limits import MotionLimits
    model = RobotKinematics(a.urdf, 'arm_a_base', 'arm_a_tcp')
    limits = MotionLimits(speed_scale=1.)
    limits.check_urdf(a.urdf, model.names)
    planner = TrajectoryPlanner(model, limits.velocity, limits.acceleration)
    path = Path(a.poses)
    if path.suffix != '.npy':
        raise ValueError('Use a .npy pose file')
    if path.exists():
        old = np.load(path, allow_pickle=False)
        if old.ndim != 2 or old.shape[1] != 6 or len(old) >= 4 or not np.isfinite(old).all():
            raise ValueError('Pose file invalid or already has four poses; choose a new file')
    else:
        old = np.empty((0,6))
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)/'snapshot'
        call('perception.scout_map','capture','--with-joint-state','--cameras',CAMERA,'--out',out)
        with np.load(out/(CAMERA+'.npz'), allow_pickle=False) as f:
            state = dict(zip(f['state_names'].tolist(),f['state_values'].tolist()))
        q = np.array([state[n] for n in model.names])
    planner.check_q(q)
    if len(old) and np.any(np.max(np.abs(old-q),axis=1)<.003):
        raise ValueError('Pose duplicates an existing taught pose')
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp.npy')
    np.save(temp, np.vstack((old,q)), allow_pickle=False)
    temp.replace(path)
    print(f'Saved Arm A pose {len(old)+1}/4 to {path}: {np.round(q,5)} (rad)',flush=True)

def taught_route(q, goals):
    """Choose the nearer endpoint; include the entire entry motion."""
    q = np.asarray(q, float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError('Expected six finite joint angles')
    distances = np.max(np.abs(goals[[0, -1]] - q), axis=1)
    return list(range(len(goals))) if distances[0] <= distances[1] else list(reversed(range(len(goals))))


def load_route(session, urdf):
    """Read the same saved entry and three transitions for preview and replay."""
    root = Path(session)
    with np.load(root/'route.npz', allow_pickle=False) as f:
        order = f['order'].tolist()
        state = dict(zip(f['state_names'].tolist(), f['state_values'].tolist()))
        names = f['joint_names'].tolist()
        if str(f['urdf_sha256']) != hashlib.sha256(Path(urdf).read_bytes()).hexdigest():
            raise ValueError('URDF changed; generate a new preview')
        goals = validate_goals(f['goals'])
    expected = [PREFIX+'arm_a_joint'+str(i) for i in range(6)]
    if names != expected or not all(np.isfinite(list(state.values()))):
        raise ValueError('Invalid saved state or joint names')
    q0 = np.array([state[n] for n in names])
    if order != taught_route(q0, goals):
        raise ValueError('Invalid route order')
    segments = []
    for i in order:
        with np.load(root/f'segment_to_pose_{i+1:02d}.npz', allow_pickle=False) as f:
            t,q,tcp = f['time'],f['q'],f['tcp']
        if (t.ndim != 1 or len(t)<2 or q.shape != (len(t),6)
                or tcp.shape != (len(t),4,4) or not all(np.isfinite(x).all() for x in (t,q,tcp))
                or t[0]!=0 or np.any(np.diff(t)<=0)
                or not np.allclose(q[0],q0,atol=1e-8,rtol=0)
                or not np.allclose(q[-1],goals[i],atol=1e-8,rtol=0)):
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
    model=RobotKinematics(a.urdf,'arm_a_base','arm_a_tcp')
    limits=MotionLimits(speed_scale=1.0)
    limits.check_urdf(a.urdf,model.names)
    planner=TrajectoryPlanner(model,limits.velocity,limits.acceleration)
    if not a.execute:
        if not a.poses:
            raise ValueError('Provide --poses with four manually taught Arm A configurations')
        goals = validate_goals(np.load(a.poses, allow_pickle=False))
        for goal in goals:
            planner.check_q(goal)
        if a.reviewed_session:
            raise ValueError('--reviewed-session is for execution only')
        call('perception.scout_map','capture','--with-joint-state',
             '--cameras',CAMERA,'--out',root/'view_00')
        with np.load(root/'view_00'/'arm_a_wrist_camera.npz',allow_pickle=False) as f:
            state=dict(zip(f['state_names'].tolist(),f['state_values'].tolist()))
        if not all(np.isfinite(list(state.values()))):
            raise ValueError('Invalid start state')
        # Arm B is not commanded or used for imaging; retain its observed
        # stationary pose for preview and the existing feedback interlock.
        keys = [PREFIX+'arm_b_joint'+str(i) for i in range(6)]
        arm_b = np.array([state[n] for n in keys])
        model_b = RobotKinematics(a.urdf, 'arm_b_base', 'arm_b_tcp')
        if model_b.names != keys or np.any(arm_b < model_b.lower) or np.any(arm_b > model_b.upper):
            raise ValueError('Stationary Arm B pose violates URDF limits or naming')
        q=np.array([state[n] for n in model.names]); planner.check_q(q)
        order=taught_route(q, goals)
        print('Taught pose order:',[i+1 for i in order],flush=True)
        for i in order:
            goal=goals[i]
            tr=planner.plan_joint_trajectory(q,goal)
            duration=float(tr.time[-1]/limits.speed_scale)
            print(f'Pose {i+1}: delta (deg) {np.round(np.degrees(goal-q),1)}, {duration:.1f} s',flush=True)
            if np.max(np.abs(goal-q))>np.pi:
                print('Large joint travel; verify full path and cable clearance.',flush=True)
            np.savez_compressed(root/f'segment_to_pose_{i+1:02d}.npz',q=tr.q,tcp=tr.tcp,time=tr.time/limits.speed_scale,stage=tr.stage,map_frame='arm_a_base')
            q=goal
        np.savez_compressed(root/'route.npz',order=order,state_names=list(state),state_values=list(state.values()),joint_names=model.names,goals=goals,urdf_sha256=hashlib.sha256(Path(a.urdf).read_bytes()).hexdigest())
        print('Preview only; no motion. Review all four segments including entry. No collision certification.',flush=True)
        return

    if a.poses:
        raise ValueError('Execution uses the saved reviewed route; do not pass --poses')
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
    from control.arm_a_scout_controller import ArmAScoutController
    with open(a.config) as f:
        cfg=yaml.safe_load(f)['arms']
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node=Node('scout_arm_a')
    try:
        c=ArmAScoutController(node,cfg,state)
        # Existing feedback check compares both arms and jaws to the preview state.
        c.acquire()
        if input('Confirm all four swept paths including entry have been verified, cell unchanged, exclusive control and E-stop ready. Type SCAN: ').strip()!='SCAN':
            print('Cancelled; no robot motion.')
            return
        c.acquire()
        jaw=state[PREFIX+'arm_a_gripper_width_joint']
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
                 '--cameras',CAMERA,'--out',root/f'view_{capture_index:02d}')
            c.acquire()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    print('Four Arm A observations saved. No automatic return or other arm motion.', flush=True)



def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd',required=True)
    s = sub.add_parser('teach',help='Read current Arm A pose; no motion')
    s.add_argument('--poses',required=True)
    s.add_argument('--urdf',default='urdf/cell_robotiq.urdf')
    s.set_defaults(func=teach)
    s = sub.add_parser('preview',help='Save reviewed-route candidate; no motion')
    s.add_argument('--poses',required=True)
    s.add_argument('--session',required=True)
    s.add_argument('--urdf',default='urdf/cell_robotiq.urdf')
    s.set_defaults(func=scan,execute=False,reviewed_session=None)
    s = sub.add_parser('capture',help='Replay reviewed Arm A route and save wrist observations')
    s.add_argument('--session',required=True)
    s.add_argument('--reviewed-session',required=True)
    s.add_argument('--urdf',default='urdf/cell_robotiq.urdf')
    s.add_argument('--config',default='config.yaml')
    s.add_argument('--execute',action='store_true',required=True)
    s.set_defaults(func=scan,poses=None)
    a=p.parse_args()
    a.func(a)

if __name__=='__main__':
    main()
