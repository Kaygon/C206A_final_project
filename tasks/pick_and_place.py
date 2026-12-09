"""Arm B pick-and-place in one go: ONE typed START, then pick, carry, place, release, retreat.

Needs running: cameras, model, publish_calib (C), place_planner.py run (F, auto mode, started BEFORE
the pick so it sees the cover on the table), SAM3 (D) and grasp_pose_transformer (G).

Smooth: the arm segments between gripper actions are streamed as one motion
  [pre-grasp + descent]  close  [lift + carry to place_pre + descent]  open  [retreat]
with short holds (0.3 s) instead of separate stop/start stages.
The place plan is made right after the jaw closes, from the grasp place_planner measured.
If the place is not decided, the cover is only lifted and the run stops.

Safety that stays: jaw must close inside --contact-window (cover in the jaw), tracking/feedback
checks, arm A monitored, no other command publisher. NOT collision checked. Hold the E-stop.

  python -u -m tasks.pick_and_place                 # capture + print the pick, no motion
  python -u -m tasks.pick_and_place --execute --close-target 0.82 --contact-window 0.83 0.90
"""
import argparse
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseArray
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String

from motion_planning.frozen_preview import FrozenPreview
from motion_planning.motion_limits import MotionLimits
from motion_planning.robot_kinematics import RobotKinematics
from motion_planning.trajectory_planner import TrajectoryPlanner
from tasks.full_grasp import FullPlan
from tasks.full_place import PlaceController, gate, pose_to_T, stage_curve


def chain(*segments):
    """Join (curve, duration) segments end to start into one curve. Ends must match."""
    for (c0, d0), (c1, _) in zip(segments, segments[1:]):
        if np.max(np.abs(c0(d0) - c1(0.))) > 1e-4:
            raise ValueError('Segments do not join')
    starts = np.cumsum([0.] + [d for _, d in segments])

    def curve(t):
        i = min(int(np.searchsorted(starts, t, side='right')) - 1, len(segments) - 1)
        c, d = segments[max(i, 0)]
        return c(float(np.clip(t - starts[max(i, 0)], 0., d)))
    return curve, float(starts[-1])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--yes', action='store_true', help='skip the START prompt (already authorized by tasks.auto_demo)')
    p.add_argument('--close-target', type=float, default=.82)
    p.add_argument('--contact-window', type=float, nargs=2, default=[.83, .90])
    p.add_argument('--gripper-speed', type=float, default=.1)
    p.add_argument('--open-target', type=float, default=1.)
    p.add_argument('--velocity', type=float, default=.25, help='joint velocity cap (rad/s); was 0.15')
    p.add_argument('--acceleration', type=float, default=.40)
    p.add_argument('--speed-scale', type=float, default=1.)
    p.add_argument('--hold', type=float, default=.3, help='pause (s) at each gripper action / segment start')
    p.add_argument('--urdf', default='urdf/cell_robotiq.urdf')
    p.add_argument('--config', default='config.yaml')
    p.add_argument('--capture-timeout', type=float, default=60.)
    p.add_argument('--place-timeout', type=float, default=8., help='s to wait for the place decision after closing')
    a = p.parse_args()
    limits = MotionLimits(a.velocity, a.acceleration, a.speed_scale)
    if not 0 <= a.close_target <= a.contact_window[0] <= a.contact_window[1] < .99 or not 0 < a.gripper_speed <= .2:
        p.error('Invalid jaw parameters')
    if a.execute and not a.yes and not sys.stdin.isatty():
        p.error('Physical execution requires an interactive terminal')
    urdf = str(Path(a.urdf).resolve())
    limits.check_urdf(urdf, RobotKinematics(urdf, 'arm_b_base', 'arm_b_tcp').names)
    print(f'Execution caps: {limits.execution_velocity:g} rad/s, {limits.execution_acceleration:g} rad/s^2', flush=True)

    root = Path('grasp_runs'); root.mkdir(exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix='run-', dir=root)).resolve() / 'frozen_trajectory.npz'
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        # 1. freeze one grasp (same as tasks.full_grasp)
        node = FrozenPreview(limits=limits)
        if not node.set_parameters([Parameter('output', value=str(path))])[0].successful:
            raise RuntimeError('Could not set output path')
        deadline = time.monotonic() + a.capture_timeout
        while rclpy.ok() and not path.is_file():
            if time.monotonic() >= deadline:
                raise RuntimeError('No valid grasp before capture timeout. Are SAM3 (D) and grasp_pose_transformer (G) '
                                   'running, and is the arm near the cover?')
            rclpy.spin_once(node, timeout_sec=.1)
        node.destroy_node(); node = None
        plan = FullPlan(path, urdf, limits)
        for i, name in enumerate(('pre-grasp', 'descent', 'lift')):
            print(f'{name:>10}: {plan.duration(i):5.1f} s', flush=True)
        print('Then: place planned from the measured grasp right after the jaw closes. NOT collision checked.', flush=True)
        if not a.execute:
            print('READ ONLY (no --execute). No robot commands.', flush=True)
            return

        with open(a.config) as f:
            cfg = yaml.safe_load(f)['arms']
        node = Node('pick_and_place')
        got = {}
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(PoseArray, '/place/base_waypoints', lambda m: got.update(wp=(time.time(), m)), latched)
        node.create_subscription(String, '/place/status', lambda m: got.update(status=(time.time(), m.data)), latched)
        print('Watch arm A, the engine and cables. Hold the E-stop.', flush=True)
        if not a.yes:
            gate(node, 'START')
        plan.verify_file(fresh=True)

        c = PlaceController(node, cfg, plan.state)
        c.hold_before, c.hold_after, c.acquire_s = a.hold, 2., a.hold
        c.max_rate = limits.execution_velocity
        seg = lambda s: (lambda t: plan.curve(s, t), plan.duration(s))

        # 2. pick: pre-grasp + descent in one motion, close
        c.acquire()
        c.move(*chain(seg(0), seg(1)))
        print(f'At the grasp pose (joint error {np.degrees(c.end_error):.2f} deg).', flush=True)
        c.set_start(plan.curve(2, 0.), 1.); c.acquire()
        g = c.close(a.close_target, a.gripper_speed, a.contact_window)
        t_closed = time.time()
        print(f'Closed on the cover (jaw {g:.3f}).', flush=True)

        # 3. place decision from place_planner (measured grasp), then plan from the lift end
        place = None
        while rclpy.ok() and time.time() < t_closed + a.place_timeout:
            rclpy.spin_once(node, timeout_sec=.05)
            st, wp = got.get('status'), got.get('wp')
            if st and wp and st[0] > t_closed + .2 and wp[0] > t_closed + .2:
                if 'UNDECIDED' not in st[1]:
                    place = wp[1]
                    break
        print('Place: ' + (got.get('status', (0, 'no /place/status. Is place_planner.py run (F) running?'))[1]), flush=True)
        lift = seg(2)
        targets = None
        if place is not None and place.header.frame_id == 'arm_b_base' and len(place.poses) == 3:
            targets = [pose_to_T(q) for q in place.poses]
            model = RobotKinematics(urdf, 'arm_b_base', 'arm_b_tcp')
            traj = TrajectoryPlanner(model, a.velocity, a.acceleration).plan(lift[0](lift[1]), targets)
            pc = [stage_curve(traj, s, a.speed_scale) for s in range(3)]
            tcp0 = traj.tcp[traj.stage == 0][:, 2, 3]
            if tcp0.min() < targets[0][2, 3] - .05:
                print('Carry move dips > 5 cm below place_pre: not placing.', flush=True)
                targets = None
        c.set_start(lift[0](0.), g); c.acquire()
        if targets is None:
            c.move(*lift)
            print('Lifted only (place not decided). Check, then use tasks.full_place.', flush=True)
            return

        # 4. lift + carry + descent in one motion, open, retreat
        c.move(*chain(lift, pc[0], pc[1]))
        c.set_start(pc[1][0](pc[1][1]), g); c.acquire()
        g = c.open_jaw(a.open_target, a.gripper_speed)
        c.set_start(pc[2][0](0.), g); c.acquire()
        c.move(*pc[2])
        print('Pick and place complete.', flush=True)
    except KeyboardInterrupt:
        print('Interrupted. No further stages commanded; inspect robot.', flush=True)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
