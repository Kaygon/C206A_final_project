"""Simulation demo: plan the carry from "cover lifted" to pre-place.

  python3 -m planning_rrt.sim_demo --sim ~/rrt_data/sim/demo_1210 \
      --cover X Y YAW_DEG [--engine-pose X Y YAW_DEG] \
      [--foam-auto | --extra-obstacles planning_rrt/obstacles_foam.yaml]

Reads the snapshot only (plus calibration/place_goal.yaml). No topic,
no robot. Start = the lifted pose above the cover, rebuilt the way the
team's grasp code builds it (tool straight down, jaw across the cover
width, 100 mm straight lift). Goal = pre-place from place_goal.yaml.
Plans with held_part enabled, runs the independent check, saves a SIM
plan in SNAPSHOT/plans/ for the RViz preview.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from motion_planning.robot_kinematics import RobotKinematics

from . import planner, sim
from .check_trajectory import Model, check
from .scene import ARM_JOINTS, BASE, JAW, TIP, URDF
from .scene import calibration_frames, load_obstacles

PLACE_GOAL = sim.REPO / 'calibration' / 'place_goal.yaml'
FOAM = (.065, .251, .325)       # thickness, width, height (m), standing


def lifted_pose(x, y, yaw_deg, height):
    """In: cover centre x, y (world, m), direction of its long axis
    (deg from world +x), tool point height (m).
    Out: 4x4 world-from-tcp: tool down, jaw axis across the cover."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    T = np.eye(4)
    T[:3, 0] = [-s, c, 0]       # tcp x = jaw closing axis
    T[:3, 1] = [c, s, 0]        # tcp y = cover long axis
    T[:3, 2] = [0, 0, -1]       # tcp z = down
    T[:3, 3] = [x, y, height]
    return T


def matrix(entry):
    """In: dict with xyz_m and xyzw (place_goal.yaml). Out: 4x4."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(entry['xyzw']).as_matrix()
    T[:3, 3] = entry['xyz_m']
    return T


def pre_place_pose(goal, T_world_fixture, T_tool0_tcp, approach):
    """In: place_goal.yaml content, world-from-place_fixture,
    tool0-from-tcp, approach height (m). Same formula as the team's
    place_planner.place_targets. Out: 4x4 world-from-tcp at pre-place."""
    pre = T_world_fixture @ matrix(goal['T_fixture_obj']) \
        @ np.linalg.inv(matrix(goal['T_tool0_obj_teach']))
    pre[:3, 3] += T_world_fixture[:3, 2] * approach
    return pre @ T_tool0_tcp


def foam_between(a, b, table_z):
    """In: two world points (the lifted and the pre-place tool points),
    mat height (m). Puts the foam block on the mat at their midpoint
    (x, y), thin side along the line, 0.251 m face across it.
    Out: obstacle dict (box, world frame)."""
    mid, line = (a[:2] + b[:2]) / 2, b[:2] - a[:2]
    yaw = float(np.degrees(np.arctan2(line[1], line[0])))
    return dict(name='foam_block', UNMEASURED=True, type='box',
                frame='world', rpy_deg=[0., 0., round(yaw, 1)],
                xyz=[round(float(mid[0]), 3), round(float(mid[1]), 3),
                     round(table_z + FOAM[2] / 2, 4)],
                size=list(FOAM))


def closest_ik(model, target, seed, rng, tries=40):
    """In: team's kinematics, 4x4 arm_b_base-from-tcp, seed joints,
    random generator. Out: the valid IK solution closest to the seed,
    or None."""
    best = None
    for k in range(tries + 1):
        s = seed if k == 0 else np.clip(
            seed + rng.uniform(-1.5, 1.5, 6), model.lower, model.upper)
        try:
            rc, q, (pos, rot) = model.solve(target, s)
        except (ValueError, RuntimeError):
            continue
        ok = rc >= 0 and pos <= planner.IK_POSITION_TOL \
            and rot <= planner.IK_ROTATION_TOL
        if not ok or not planner.inside_limits(model, q):
            continue
        if best is None or np.abs(q - seed).max() < np.abs(best - seed).max():
            best = q
    return best


def show(label, T):
    """In: text, 4x4 world pose. Prints position and tool direction."""
    print(f'{label}: xyz {np.round(T[:3, 3], 3).tolist()} m, tool axis '
          f'{np.round(T[:3, 2], 2).tolist()}, jaw axis '
          f'{np.round(T[:3, 0], 2).tolist()}')


def parse_args():
    """Out: parsed command line arguments."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--sim', required=True, help='snapshot folder')
    p.add_argument('--cover', type=float, nargs=3, required=True,
                   metavar=('X', 'Y', 'YAW_DEG'),
                   help='cover centre (world, m) and long axis (deg)')
    p.add_argument('--engine-pose', type=float, nargs=3,
                   metavar=('X', 'Y', 'YAW_DEG'))
    p.add_argument('--extra-obstacles', help='second obstacle file')
    p.add_argument('--foam-auto', action='store_true',
                   help='foam block on the mat, half way between the '
                        'lifted and the pre-place tool points')
    p.add_argument('--table-z', type=float, default=.079,
                   help='mat top in world (m)')
    p.add_argument('--lift', type=float, default=.10,
                   help="the team's lift_mm, in m")
    p.add_argument('--approach', type=float, default=.10,
                   help="the team's --approach-m")
    p.add_argument('--jaw', type=float, default=.86,
                   help='jaw fraction closed on the cover')
    p.add_argument('--place-goal', default=str(PLACE_GOAL))
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def load_scene(a, f, lifted, pre):
    """In: arguments, snapshot files, lifted and pre-place poses.
    Out: (obstacle list with held_part on, ignored pairs)."""
    obstacles, pairs = load_obstacles(f['obstacles.yaml'], ['held_part'])
    if a.extra_obstacles:
        obstacles = obstacles + load_obstacles(a.extra_obstacles)[0]
    if a.foam_auto:
        foam = foam_between(lifted[:3, 3], pre[:3, 3], a.table_z)
        print(f"foam block (auto): centre {foam['xyz']} m, yaw "
              f"{foam['rpy_deg'][2]} deg, size {foam['size']} m")
        obstacles = obstacles + [foam]
    names = [o['name'] for o in obstacles]
    if len(set(names)) != len(names):
        raise SystemExit(f'two obstacles share a name: {sorted(names)}')
    print('obstacles: ' + ', '.join(
        o['name'] + (' (UNMEASURED)' if o.get('UNMEASURED') else '')
        for o in obstacles))
    return obstacles, pairs


def main():
    """Command line entry: poses, obstacles, plan, check, save."""
    a = parse_args()
    f = sim.files(a.sim)
    mark = sim.tag(a.sim, a.engine_pose)
    print(f'SIM {mark}: snapshot files only. Nothing moves the robot.')
    state = json.loads(f['state.json'].read_text())
    state[JAW] = a.jaw
    frames = sim.move_engine(
        calibration_frames(f['camera_calibration.yaml']), a.engine_pose)

    goal = yaml.safe_load(Path(a.place_goal).read_text())
    print(f"place goal: {a.place_goal} (repository file, taught "
          f"{goal['date']})")
    F = Model(URDF).fk(state)
    W_base = F['arm_b_base']
    T_tool0_tcp = np.linalg.inv(F['arm_b_tool0']) @ F['arm_b_tcp']
    grasp_z = a.table_z + goal['tcp_at_teach_in_fixture_mm'][2] / 1000
    lifted = lifted_pose(*a.cover, grasp_z + a.lift)
    pre = pre_place_pose(goal, frames[sim.ENGINE], T_tool0_tcp, a.approach)
    show('engine seat (place_fixture)', frames[sim.ENGINE])
    show(f'grasp height {grasp_z:.3f} m; lifted pose', lifted)
    show('pre-place pose', pre)
    obstacles, pairs = load_scene(a, f, lifted, pre)

    model = RobotKinematics(str(URDF), BASE, TIP)
    seed = np.array([state[n] for n in ARM_JOINTS])
    start = closest_ik(model, np.linalg.inv(W_base) @ lifted, seed,
                       np.random.default_rng(a.seed))
    if start is None:
        raise SystemExit('NO PLAN: the lifted pose is out of reach (IK)')
    print(f'lifted joints (deg): {np.round(np.degrees(start), 1).tolist()}')
    try:
        result = planner.plan(start, state, obstacles,
                              goal_pose=np.linalg.inv(W_base) @ pre,
                              jaws=[a.jaw], ignore_pairs=pairs,
                              seed=a.seed, calib=frames)
    except planner.PlanningError as error:
        raise SystemExit(f'NO PLAN ({type(error).__name__}): {error}')
    result.sim = mark
    out = Path(a.sim).expanduser() / 'plans' / time.strftime(
        'demo_%m%d_%H%M%S.npz')
    digest = planner.save_plan(result, out)
    print(f'PLAN OK: {len(result.waypoints)} waypoints, '
          f'{result.durations.sum():.1f} s at planning caps\n'
          f'saved {out}\nsha256 {digest}\n\nINDEPENDENT CHECK')
    verdict = check(out, obstacles=obstacles, ignore_pairs=pairs,
                    calib=frames, sim=mark)['verdict']
    print(f'\nCHECK {verdict} (a SIM plan never gets PASS)\npreview:\n'
          f'  python3 -m planning_rrt.preview {out} --sim {a.sim} --speed 2')


if __name__ == '__main__':
    main()
