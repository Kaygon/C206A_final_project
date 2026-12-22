"""Fixed HOME pose for both arms: save it once, go back to it any time.

  python -u -m tasks.home_pose --save      # arms are standing in the pose you want (press Enter)
  python -u -m tasks.home_pose --set-deg A0 .. A5 B0 .. B5   # write HOME from typed joint angles (no motion)
  python -u -m tasks.home_pose             # plan + print only (no motion)
  python -u -m tasks.home_pose --execute   # both arms to HOME together (press Enter)

The pose is stored in calibration/home_pose.yaml (joint angles of arm A and arm B).
The move is a joint interpolation. Each arm's path is checked against the overhead frame, a dip limit and the
other arm (standing at its start and at HOME). Then both arms move TOGETHER in one stream: the timing is checked
every 0.1 s so the two arms' boxes stay apart (one arm may start a little later). If no timing keeps them apart,
they go one at a time (B then A, or A then B). If nothing is clear, nothing moves.
It is NOT checked against the engine, the table, cables or a person: watch it and hold the E-stop.
The gripper is not touched (a cover that is still held stays held).
Wrist 3 (joint 5) goes to the nearest equivalent angle (+-360 deg is the same pose), not the stored number.
"""
import argparse
import itertools
import sys
import time

import numpy as np
import rclpy
import yaml
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

from control.two_arms import ArmBoxes, DualController, arm_a_controller, set_state
from motion_planning.motion_limits import MotionLimits
from motion_planning.robot_kinematics import RobotKinematics
from motion_planning.trajectory_planner import TrajectoryPlanner
from tasks.full_place import PREFIX, PlaceController, gate, stage_curve
from tasks.pick_and_place import chain
from tasks.look_at_cover import T_of

HOME_FILE = 'calibration/home_pose.yaml'
ARMS = ('arm_a', 'arm_b')
AT_HOME_RAD = np.radians(1.0)  # "already home" if every joint is within 1 deg


def read_state(c):
    """Real joints of both arms now (fresh feedback). Returns (state dict, {arm: q}, {arm: jaw})."""
    state, qs, jaws = {}, {}, {}
    for arm in ARMS:
        q, g = c.snapshot(arm)
        qs[arm], jaws[arm] = np.array(q, float), float(g)
        for i, v in enumerate(q):
            state[f'{PREFIX}{arm}_joint{i}'] = float(v)
        state[f'{PREFIX}{arm}_gripper_width_joint'] = float(g)
    return state, qs, jaws


def countdown(node, what, seconds):
    """Count down with fresh joint feedback coming in. False if Ctrl-C was pressed."""
    print(f'\n>>> {what} in {seconds} s. Hand on the E-stop. Ctrl-C cancels.', flush=True)
    try:
        for s in range(seconds, 0, -1):
            print(f'    {s} ...', flush=True)
            end = time.monotonic() + 1.
            while time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=.02)
    except KeyboardInterrupt:
        print('    cancelled: the arms stay where they are.', flush=True)
        return False
    return True


def load_home():
    try:
        with open(HOME_FILE) as f:
            d = yaml.safe_load(f) or {}
        return {arm: np.array(d[arm]['joints_rad'], float) for arm in ARMS}, d.get('saved', '?')
    except (OSError, KeyError, TypeError):
        raise SystemExit(f'No HOME pose yet ({HOME_FILE}). Put both arms in the pose you want and run: '
                         'python -u -m tasks.home_pose --save')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--save', action='store_true', help='store the arms\' CURRENT joints as HOME')
    p.add_argument('--set-deg', type=float, nargs=12, metavar='DEG',
                   help='store HOME from 12 joint angles in degrees (arm A j0..j5, then arm B j0..j5); no motion')
    p.add_argument('--execute', action='store_true')
    p.add_argument('--one-at-a-time', action='store_true', help='never move both arms together')
    p.add_argument('--yes', action='store_true', help='no Enter prompt (used by tasks.run_home, with --countdown)')
    p.add_argument('--countdown', type=int, default=0, help='s to count down before the arms move (nothing to wait for if '
                   'they are at HOME already). Ctrl-C in it cancels the trip: exit code 3')
    p.add_argument('--what', default='Both arms go to the HOME pose', help='text of the countdown')
    p.add_argument('--velocity', type=float, default=.375)
    p.add_argument('--acceleration', type=float, default=.75)
    p.add_argument('--max-travel-deg', type=float, default=220., help='refuse bigger moves of joints 0-4 (wrist 3 = joint 5 may turn up to its limits: it only spins the gripper)')
    p.add_argument('--plan-budget-s', type=float, default=180., help='seconds to search for a clear way home')
    p.add_argument('--arm-gap', type=float, default=.03, help='margin between the two arms\' boxes (m)')
    p.add_argument('--frame-margin', type=float, default=.03, help='margin to the overhead frame (m)')
    p.add_argument('--urdf', default='urdf/cell_robotiq.urdf')
    p.add_argument('--config', default='config.yaml')
    a = p.parse_args()
    if (a.save or (a.execute and not a.yes)) and not sys.stdin.isatty():
        p.error('This needs an interactive terminal (or --yes for --execute)')

    if a.set_deg:
        qd = {'arm_a': a.set_deg[:6], 'arm_b': a.set_deg[6:]}
        with open(HOME_FILE, 'w') as f:
            yaml.safe_dump({'saved': time.strftime('%Y-%m-%d %H:%M:%S') + ' (typed with --set-deg)',
                            **{arm: {'joints_rad': [float(np.radians(v)) for v in qd[arm]],
                                     'joints_deg': [float(v) for v in qd[arm]]} for arm in ARMS}}, f, sort_keys=False)
        print(f'Saved {HOME_FILE}: arm A {qd["arm_a"]}, arm B {qd["arm_b"]} (deg). Nothing moved.', flush=True)
        print('Next: python -u -m tasks.home_pose   (plan only), then --execute', flush=True)
        return

    with open(a.config) as f:
        cfg = yaml.safe_load(f)['arms']
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node('home_pose')
    buf = Buffer(cache_time=Duration(seconds=30.))
    tfl = TransformListener(buf, node)
    try:
        c = PlaceController(node, cfg, {})
        for _ in range(60):
            rclpy.spin_once(node, timeout_sec=.05)
        state, qs, jaws = read_state(c)

        if a.save:
            print('Arms now (deg):', flush=True)
            for arm in ARMS:
                print(f'  {arm}: {np.round(np.degrees(qs[arm]), 1).tolist()}  (jaw {jaws[arm]:.2f})', flush=True)
            print('This becomes HOME: the start AND end pose of every run. Both arms must stand still, open and clear.',
                  flush=True)
            gate(node, 'SAVE')
            with open(HOME_FILE, 'w') as f:
                yaml.safe_dump({'saved': time.strftime('%Y-%m-%d %H:%M:%S'),
                                **{arm: {'joints_rad': [float(v) for v in qs[arm]],
                                         'joints_deg': [round(float(v), 2) for v in np.degrees(qs[arm])]}
                                   for arm in ARMS}}, f, sort_keys=False)
            print(f'Saved {HOME_FILE}.', flush=True)
            return

        home, saved = load_home()
        limits = MotionLimits(a.velocity, a.acceleration, 1.)
        boxes = ArmBoxes(a.urdf, a.arm_gap)
        models = {arm: RobotKinematics(a.urdf, f'{arm}_base', f'{arm}_tcp') for arm in ARMS}
        for arm in ARMS:
            limits.check_urdf(a.urdf, models[arm].names)
        planners = {arm: TrajectoryPlanner(models[arm], a.velocity, a.acceleration) for arm in ARMS}

        # world height of each arm's TCP along a path (dip check)
        for _ in range(20):
            rclpy.spin_once(node, timeout_sec=.05)
        T_wb = {}
        for arm in ARMS:
            try:
                T_wb[arm] = np.linalg.inv(T_of(buf.lookup_transform(f'{arm}_base', 'world', Time(),
                                                                    timeout=Duration(seconds=2.))))
            except Exception as e:
                raise RuntimeError(f'No tf {arm}_base <- world ({e}). Is the calibration terminal running?')

        for arm in ARMS:  # wrist 3: the equivalent angle (+-360) nearest to now that is inside the joint limits
            lo, hi = models[arm].lower[5], models[arm].upper[5]
            opts = [home[arm][5] + k * 2 * np.pi for k in range(-2, 3)]
            opts = [v for v in opts if lo <= v <= hi] or [home[arm][5]]
            home[arm][5] = min(opts, key=lambda v: abs(v - qs[arm][5]))
            bad = [i for i in range(6) if not models[arm].lower[i] - 1e-8 <= home[arm][i] <= models[arm].upper[i] + 1e-8]
            if bad:
                raise SystemExit(f'{arm}: HOME joint(s) {bad} outside the joint limits ' +
                                 ', '.join(f'j{i} {np.degrees(home[arm][i]):.0f} deg (limits {np.degrees(models[arm].lower[i]):.0f}'
                                           f'..{np.degrees(models[arm].upper[i]):.0f})' for i in bad) + '. Nothing moved.')
        todo = [arm for arm in ARMS if np.max(np.abs(qs[arm] - home[arm])) > AT_HOME_RAD]
        print(f'HOME saved {saved}.', flush=True)
        for arm in ARMS:
            err = np.degrees(np.max(np.abs(qs[arm] - home[arm])))
            print(f'  {arm}: {"at HOME" if arm not in todo else f"{err:.0f} deg away"}  (jaw {jaws[arm]:.2f}); now (deg) '
                  f'{np.round(np.degrees(qs[arm]), 1).tolist()}', flush=True)
        if jaws['arm_b'] < .9:
            print('  Arm B jaw is closed: it keeps whatever it holds on the way home.', flush=True)
        if not todo:
            print('Both arms are already at HOME.', flush=True)
            return

        def lowest(arm, st, q):
            """Lowest world z of the wrist end of `arm` at joints q: wrists, camera, gripper, fingers (the parts that
            reach the engine; the shoulder parts near the base are always low and say nothing)."""
            s2 = dict(st)
            s2.update({f'{PREFIX}{arm}_joint{i}': float(v) for i, v in enumerate(q)})
            R, cc, h, names = boxes.boxes(s2, arm)
            bot = cc[:, 2] - np.sum(np.abs(R[:, 2, :]) * h, axis=1)
            keep = [any(k in n for k in ('wrist', 'rq', 'camera', 'tcp', 'gripper', 'tool')) for n in names]
            return float(np.min(bot[keep]))

        def check_seg(arm, st, q0, q1, floor):
            """floor: no part of the arm may go lower than this (world z) anywhere on the way. It is set from the
            START and HOME poses of the whole trip, so a two-step plan cannot reach down between them."""
            traj = planners[arm].plan_joint_trajectory(q0, q1)
            pr = boxes.path_problem(traj.q, arm, st) or boxes.ceiling_problem(traj.q, arm, st, a.frame_margin)
            if pr:
                return None, pr
            low = min(lowest(arm, st, q) for q in traj.q[::3])
            if low < floor:
                return None, (f'{arm}: a part would go {1000 * (floor - low):.0f} mm lower than at the start/HOME '
                              f'(down to z {1000 * low:.0f} mm: engine/table)')
            return traj, None

        # if the straight joint move is not clear, go in two steps: first only some joints (fold the elbow first,
        # ...), then the rest. Each step is checked the same way.
        VIAS = ([], [2], [2, 3, 4, 5], [1], [0, 3, 4, 5], [0], [1, 2])

        def plan_arm(arm, st):
            q0 = np.array([st[f'{PREFIX}{arm}_joint{i}'] for i in range(6)])
            travel = np.degrees(np.max(np.abs(home[arm][:5] - q0[:5])))
            if travel > a.max_travel_deg:
                return None, None, f'{arm}: joint travel {travel:.0f} deg > {a.max_travel_deg:.0f}'
            floor = min(lowest(arm, st, q0), lowest(arm, st, home[arm])) - .01
            first_why = None
            # candidate middle poses: whole joints first (VIAS), then a grid of fractions of the way per joint
            # (0, 1/2, 1 for joints 0-4; wrist 3 half way), simplest first; every step is checked the same way
            grid = [np.r_[f, .5] for f in itertools.product((0., .5, 1.), repeat=5)]
            # elbow (joint 2) ahead of the shoulder (joint 1) first: an arm stretched over the engine that lifts its
            # shoulder before folding the elbow swings the forearm into the overhead beam (12/17, after check_place)
            grid.sort(key=lambda f: (round(f[1] - f[2], 2), np.sum(np.abs(f[:5] - np.round(f[:5])))))
            cands = [None] + [('first', f) for f in VIAS if f] + [('frac', f) for f in grid]
            t_end = time.monotonic() + a.plan_budget_s
            print(f'{arm}: looking for a clear way home (up to {a.plan_budget_s:.0f} s)...', flush=True)
            for cand in cands:
                if time.monotonic() > t_end:
                    break
                pts = [q0, home[arm]]
                if cand is not None:
                    v = q0.copy()
                    if cand[0] == 'first':
                        v[cand[1]] = home[arm][cand[1]]
                    else:
                        v = q0 + cand[1] * (home[arm] - q0)
                    if np.max(np.abs(v - q0)) < 1e-3 or np.max(np.abs(v - home[arm])) < 1e-3:
                        continue
                    pts = [q0, v, home[arm]]
                first = cand
                trajs, why = [], None
                for p0, p1 in zip(pts[:-1], pts[1:]):
                    traj, why = check_seg(arm, st, p0, p1, floor)
                    if why:
                        break
                    trajs.append(traj)
                if why is None:
                    how = 'one move' if first is None else (f'joints {first[1]} first' if first[0] == 'first' else
                                                            'via a middle pose')
                    return trajs, (travel, how), None
                first_why = first_why or why
            return None, None, first_why

        plans, reasons = None, []
        for order in (('arm_b', 'arm_a'), ('arm_a', 'arm_b')):
            order = [x for x in order if x in todo]
            st, steps, bad = dict(state), [], None
            for arm in order:
                traj, travel, why = plan_arm(arm, st)
                if why:
                    bad = why
                    break
                steps.append((arm, traj, travel))
                st.update({f'{PREFIX}{arm}_joint{i}': float(v) for i, v in enumerate(home[arm])})
            if bad is None and not boxes.clear(st):
                bad = 'the two HOME poses are too close to each other'
            if bad is None:
                plans = steps
                break
            reasons.append(f'order {" then ".join(order)}: {bad}')
        if plans is None:
            raise RuntimeError('No clear way home, nothing moved. ' + ' | '.join(reasons) +
                               '. Move the arm by hand (web page): UP and away from the engine first, then run again.')
        for arm, trajs, (travel, how) in plans:
            spin = np.degrees(trajs[-1].q[-1][5] - trajs[0].q[0][5])
            print(f'{arm}: {how} ({len(trajs)} step{"s" if len(trajs) > 1 else ""}), '
                  f'{sum(t.time[-1] for t in trajs):.1f} s, largest travel of joints 0-4 {travel:.0f} deg, '
                  f'wrist 3 turns {spin:+.0f} deg. '
                  f'NOT checked against the engine, table, cables or people.', flush=True)
        # both arms together: whole trip of each arm as one curve; find a start delay that keeps the boxes apart
        together = None
        if len(plans) == 2 and not a.one_at_a_time:
            curves = {arm: chain(*[stage_curve(t, 0, 1.) for t in trajs]) for arm, trajs, _ in plans}

            def apart(da, db):
                (ca_, ta), (cb_, tb) = curves['arm_a'], curves['arm_b']
                for t in np.arange(0., max(da + ta, db + tb) + .1, .1):
                    st = dict(state)
                    st.update({f'{PREFIX}arm_a_joint{i}': float(v) for i, v in enumerate(ca_(min(max(t - da, 0.), ta)))})
                    st.update({f'{PREFIX}arm_b_joint{i}': float(v) for i, v in enumerate(cb_(min(max(t - db, 0.), tb)))})
                    if boxes.gap_pairs(st):
                        return False
                return True
            for d in np.arange(0., max(curves['arm_a'][1], curves['arm_b'][1]), .5):
                for wait in ('arm_a', 'arm_b'):
                    if d >= curves[wait][1] + curves['arm_b' if wait == 'arm_a' else 'arm_a'][1]:
                        continue
                    da, db = (d, 0.) if wait == 'arm_a' else (0., d)
                    if apart(da, db):
                        together = (da, db)
                        break
                if together:
                    break
            if together:
                da, db = together
                print("Both arms TOGETHER: " + ('same start' if da == db == 0 else
                      f'{"arm A" if da else "arm B"} starts {max(da, db):.1f} s later') +
                      f', {max(da + curves["arm_a"][1], db + curves["arm_b"][1]):.1f} s in all.', flush=True)
            else:
                print('No timing keeps the arms apart when moving together: one at a time.', flush=True)
        if not a.execute:
            print('READ ONLY (no --execute). No robot commands.', flush=True)
            return
        if not a.yes:
            gate(node, 'HOME')
        if a.countdown > 0 and not countdown(node, a.what, a.countdown):
            sys.exit(3)
        try:
            tfl.unregister()  # no tf callbacks inside the 5 ms streaming loop
        except Exception:
            pass

        if together:
            da, db = together
            (ca0, ta), (cb0, tb) = curves['arm_a'], curves['arm_b']
            curve_a = lambda t: ca0(min(max(t - da, 0.), ta))
            for _ in range(10):
                rclpy.spin_once(node, timeout_sec=.02)
            state, qs, _ = read_state(c)
            if np.max(np.abs(ca0(0.) - qs['arm_a'])) > .003 or np.max(np.abs(cb0(0.) - qs['arm_b'])) > .003:
                raise RuntimeError('An arm moved since planning; nothing moved. Run again.')
            cd = DualController(node, cfg, {})
            cd.hold_before, cd.hold_after, cd.acquire_s = .3, 1., .3
            set_state(cd, state)
            cd.acquire()
            cd.max_rate = limits.execution_velocity
            print('Both arms -> HOME together ...', flush=True)
            res, _, _ = cd.pair(lambda q, t: cb0(min(max(t - db, 0.), tb)),
                                lambda q, v, g, t: 'done' if t >= db + tb and np.max(np.abs(cb0(tb) - q)) < .0015
                                and np.max(np.abs(v)) < .003 else None,
                                curve_a, da + ta, boxes, state, vmax=limits.execution_velocity, amax=1., kp=6.,
                                max_time=max(da + ta, db + tb) + 20.)
            if res != 'done':
                raise RuntimeError(f'Home trip stopped: {res}')
            print('Both arms at HOME.', flush=True)
            return
        ca = None
        for arm, trajs, _ in plans:
          print(f'{arm} -> HOME ...', flush=True)
          for traj in trajs:
            curve, dur = stage_curve(traj, 0, 1.)
            for _ in range(10):  # fresh feedback: planning above ran without spinning (stale > 0.3 s otherwise)
                rclpy.spin_once(node, timeout_sec=.02)
            state, qs, _ = read_state(c)  # fresh: the other arm is where it stands now
            if np.max(np.abs(curve(0.) - qs[arm])) > .003:
                raise RuntimeError(f'{arm} is not where the plan step started; stopped there. Run again.')
            if arm == 'arm_b':
                c.frozen = state
                c.hold_before, c.hold_after, c.acquire_s = .3, 1., .3
                c.max_rate = limits.execution_velocity
                c.acquire()
                c.move(curve, dur)
            else:
                if ca is None:
                    ca = arm_a_controller(node, cfg)
                    ca.hold_before, ca.hold_after, ca.acquire_s = .3, 1., .3
                set_state(ca, state, swapped=True)
                ca.max_rate = limits.execution_velocity
                ca.acquire()
                ca.move(curve, dur)
          print(f'{arm} at HOME.', flush=True)
        print('Both arms at HOME.', flush=True)
    except KeyboardInterrupt:
        print('Interrupted. Inspect robot.', flush=True)
        sys.exit(130)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
