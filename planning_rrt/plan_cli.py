"""Command line for the planner. Plans and saves a file; never moves an arm.

Run from the repository root, after sourcing setup.bash:

  python3 -m planning_rrt.plan_cli --diagnose
  python3 -m planning_rrt.plan_cli --diagnose --joints-deg J0 J1 J2 J3 J4 J5
  python3 -m planning_rrt.plan_cli --goal-joints-deg J0 J1 J2 J3 J4 J5
  python3 -m planning_rrt.plan_cli --goal-pose X Y Z QX QY QZ QW
  python3 -m planning_rrt.plan_cli --goal-topic /place/base_waypoints

The cell state (both arms, both jaws) is read from /joint_states, or from
--state-json FILE when working without ROS.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from motion_planning.motion_limits import MotionLimits

from . import planner, sim
from .diagnose import report
from .scene import ARM_JOINTS, BASE, CALIB, JAW, OBSTACLES, PREFIX, Scene
from .scene import calibration_frames, load_obstacles, required_joints

HERE = Path(__file__).resolve().parent


def pose_matrix(xyz, quat_xyzw):
    """In: position (m), quaternion x y z w. Out: 4x4 transform."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
    T[:3, 3] = xyz
    return T


def parse_args():
    """Out: parsed command line arguments."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--diagnose', action='store_true',
                   help='only report what is too close at the current state')
    p.add_argument('--joints-deg', type=float, nargs=6,
                   help='with --diagnose: test this arm B pose. Needs no '
                        'robot (arm A is then made up) unless --state-json '
                        'is given')
    p.add_argument('--goal-joints-deg', type=float, nargs=6)
    p.add_argument('--goal-pose', type=float, nargs=7,
                   help='arm_b_tcp in arm_b_base: x y z qx qy qz qw')
    p.add_argument('--goal-topic', help='PoseArray in arm_b_base')
    p.add_argument('--goal-index', type=int, default=0,
                   help='which pose of the PoseArray (0 = pre pose)')
    p.add_argument('--state-json', help='file with {joint name: value}')
    p.add_argument('--save-state', help='write the state read to this file')
    p.add_argument('--start-joints-deg', type=float, nargs=6,
                   help='override the arm B start joints (offline tests)')
    p.add_argument('--jaw', type=float, nargs='+',
                   help='arm B jaw fractions to check, default: measured')
    p.add_argument('--obstacles',
                   help='default: obstacles.yaml, or the snapshot copy')
    p.add_argument('--sim', help='snapshot folder made by planning_rrt.sim;'
                                 ' nothing live is read')
    p.add_argument('--engine-pose', type=float, nargs=3,
                   metavar=('X', 'Y', 'YAW_DEG'),
                   help='with --sim: put place_fixture here (world, m, deg)')
    p.add_argument('--extra-obstacles',
                   help='second obstacle file, added to --obstacles '
                        '(e.g. planning_rrt/obstacles_test.yaml)')
    p.add_argument('--enable', nargs='*', default=[],
                   help='obstacle names to switch on, e.g. held_part')
    p.add_argument('--margin', type=float, default=.02)
    p.add_argument('--velocity', type=float, default=.15)
    p.add_argument('--acceleration', type=float, default=.30)
    p.add_argument('--speed-scale', type=float, default=.5)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max-iter', type=int, default=3000)
    p.add_argument('--out')
    return p.parse_args()


def offline_state(names):
    """In: joint names of the cell. Out: a made-up state for use without
    the robot: all joints 0, arm A elbow at 90 degrees, both jaws open."""
    state = {n: 0. for n in names}
    state[PREFIX + 'arm_a_joint2'] = np.pi / 2
    for n in names:
        if n.endswith('gripper_width_joint'):
            state[n] = 1.
    return state


def get_state(a):
    """In: arguments. Reads the cell state from a file or from ROS, or
    makes one up for --joints-deg without --state-json.
    Out: (state dict, PoseArray message or None)."""
    names = required_joints()
    if a.state_json:
        if a.goal_topic:
            raise SystemExit('--goal-topic needs ROS; do not use --state-json')
        state = json.loads(Path(a.state_json).read_text())
        return {n: float(state[n]) for n in names}, None
    if a.joints_deg is not None:
        print('NO ROBOT: arm A is at a made-up pose and both jaws are open. '
              'Arm B against arm A means nothing here. Give --state-json '
              'for the real cell state.')
        return offline_state(names), None
    from .live import read_live
    return read_live(names, a.goal_topic)


def get_goal(a, poses):
    """In: arguments, PoseArray or None. Out: (goal_joints, goal_pose),
    exactly one of them not None."""
    given = [a.goal_joints_deg, a.goal_pose, a.goal_topic]
    if sum(g is not None for g in given) != 1:
        raise SystemExit('give exactly one of --goal-joints-deg, '
                         '--goal-pose, --goal-topic')
    if a.goal_joints_deg is not None:
        return np.radians(a.goal_joints_deg), None
    if a.goal_pose is not None:
        return None, pose_matrix(a.goal_pose[:3], a.goal_pose[3:])
    if poses.header.frame_id != BASE:
        raise SystemExit(f'{a.goal_topic} is in {poses.header.frame_id}, '
                         f'expected {BASE}')
    p = poses.poses[a.goal_index]
    o = p.orientation
    return None, pose_matrix([p.position.x, p.position.y, p.position.z],
                             [o.x, o.y, o.z, o.w])


def diagnose(state, obstacles, pairs, a, frames=CALIB):
    """In: state, obstacles, ignored pairs, arguments, calibration file
    or frames. Prints sphere and mesh distances of every close pair,
    model facts and the verdict."""
    scene = Scene(state, obstacles, a.jaw, a.margin, ignore_pairs=pairs,
                  calib=frames)
    report(scene, np.array([state[n] for n in ARM_JOINTS]))


def main():
    """Reads the state and goal, plans, prints a summary, saves the file."""
    a = parse_args()
    frames, mark = CALIB, None
    if a.engine_pose is not None and not a.sim:
        raise SystemExit('--engine-pose needs --sim')
    if a.sim:
        if a.goal_topic or a.state_json or a.save_state:
            raise SystemExit('--sim reads the snapshot only: no '
                             '--goal-topic, --state-json, --save-state')
        f = sim.files(a.sim)
        a.state_json = str(f['state.json'])
        a.obstacles = a.obstacles or str(f['obstacles.yaml'])
        frames = sim.move_engine(
            calibration_frames(f['camera_calibration.yaml']), a.engine_pose)
        mark = sim.tag(a.sim, a.engine_pose)
        print(f'SIM {mark}: snapshot files only, nothing live is read')
    if a.joints_deg is not None and not a.diagnose:
        raise SystemExit('--joints-deg is for --diagnose; to plan from a '
                         'given pose use --state-json and --start-joints-deg')
    obstacles, pairs = load_obstacles(a.obstacles or OBSTACLES, a.enable)
    if a.extra_obstacles:
        obstacles = obstacles + load_obstacles(a.extra_obstacles)[0]
    state, poses = get_state(a)
    if a.save_state:
        Path(a.save_state).write_text(json.dumps(state, indent=1))
    given = a.joints_deg if a.joints_deg is not None else a.start_joints_deg
    if given is not None:
        state.update(zip(ARM_JOINTS, map(float, np.radians(given))))
    start = np.array([state[n] for n in ARM_JOINTS])
    print(f'start joints (deg): {np.round(np.degrees(start), 1).tolist()}, '
          f'jaw {state[JAW]:.2f}')
    print('obstacles: ' + ', '.join(o['name'] for o in obstacles))
    if a.diagnose:
        diagnose(state, obstacles, pairs, a, frames)
        return
    goal_joints, goal_pose = get_goal(a, poses)
    limits = MotionLimits(a.velocity, a.acceleration, a.speed_scale)
    try:
        result = planner.plan(start, state, obstacles, goal_joints, goal_pose,
                              a.jaw, a.margin, limits=limits,
                              ignore_pairs=pairs, seed=a.seed,
                              max_iter=a.max_iter, calib=frames)
    except planner.PlanningError as error:
        raise SystemExit(f'NO PLAN ({type(error).__name__}): {error}')
    result.sim = mark
    folder = Path(a.sim).expanduser() if a.sim else HERE
    out = a.out or str(folder / 'plans' /
                       time.strftime('plan_%m%d_%H%M%S.npz'))
    digest = planner.save_plan(result, out)
    _, duration = result.curve()
    print(f'PLAN OK: {len(result.waypoints)} waypoints, '
          f'{result.time[-1]:.1f} s at planning caps, '
          f'{duration:.1f} s at speed scale {limits.speed_scale:g}')
    for k, w in enumerate(result.waypoints):
        print(f'  waypoint {k} (deg): {np.round(np.degrees(w), 1).tolist()}')
    print(f'planner slack above the {a.margin * 1000:.0f} mm margin '
          f'(sphere model, sampled): {result.min_slack * 1000:.0f} mm')
    if result.unmeasured:
        print('PREVIEW ONLY, UNMEASURED obstacles: '
              + ', '.join(result.unmeasured))
    print(f'saved {out}\nsha256 {digest}')
    if mark:
        print('SIM PLAN: made from a snapshot. check_trajectory can never '
              'give it RESULT: PASS.')
    print('Nothing was sent to the robot.')


if __name__ == '__main__':
    main()
