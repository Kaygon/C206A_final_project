"""Arm B place workflow: carry the held cover onto the engine seat, open, retreat.

Run after a successful pick (cover in the closed gripper) while
calibration/place_planner.py run is publishing /place/base_waypoints.
Read-only unless --execute. Same safety style and controller as tasks/full_grasp.py:
plan once from the current joints, print it, START gate, then
  stage 0  joint move to place_pre (10 cm above the seat)
  stage 1  straight Cartesian descent to place_target
  -> Enter after checking the cover sits on the rim -> gripper opens
  stage 2  straight Cartesian retreat back up 10 cm
No collision checking, contact sensing or automatic recovery. Hardware E-stop in hand.

  python -u -m tasks.full_place                 # plan + print only
  python -u -m tasks.full_place --execute       # move
"""
import argparse
import select
import sys
import time

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseArray
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String

from control import one_arm
from control.remaining_controller import RemainingController
from motion_planning.motion_limits import MotionLimits
from motion_planning.robot_kinematics import RobotKinematics
from motion_planning.trajectory_planner import TrajectoryPlanner

PREFIX = 'sb_shoulder45_bimanual_'


class PlaceController(RemainingController):
    """Adds a bounded gripper OPEN at a held arm pose (mirror of RemainingController.close)."""

    def open_jaw(self, target=1.0, speed=.1, timeout=12.):
        self.verify(initial=True)
        one_arm.require_alone(self)  # one arm at a time
        q0, g0 = self.reference('arm_b')
        if not g0 < target <= 1. or not 0 < speed <= .2:
            raise ValueError('Invalid open parameters')
        prefix = self.arms['arm_b'].prefix
        jt, gt = prefix + '/external/joints', prefix + '/external/gripper'
        self.pub = self.node.create_publisher(JointState, jt, QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
        gp = self.node.create_publisher(Float64MultiArray, gt, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
        sent = False
        result = None
        try:
            if self.node.count_publishers(jt) > 1 or self.node.count_publishers(gt) > 1:
                raise RuntimeError('Another command publisher exists')
            self.active = True
            self.request('external-control/start', {'controlledBy': 'rosJazzy', 'streamType': 'joints'})
            start = previous = time.monotonic()
            stable_since, anchor = None, g0
            while rclpy.ok():
                now = time.monotonic()
                elapsed = now - start
                if now - previous > .05:
                    raise RuntimeError('Streaming deadline missed')
                previous = now
                rclpy.spin_once(self.node, timeout_sec=0)
                qa, ga = self.snapshot('arm_a')
                ra, rg = self.reference('arm_a')
                qb, g = self.snapshot('arm_b')
                if np.max(np.abs(qa - ra)) > .003 or abs(ga - rg) > .01 or np.max(np.abs(qb - q0)) > .03:
                    raise RuntimeError('Arm/standby gripper moved unexpectedly')
                if not sent and abs(g - g0) > .01:
                    raise RuntimeError('Gripper changed before command')
                self.publish(q0)
                if elapsed >= self.hold_before and not sent:
                    if gp.get_subscription_count() == 0:
                        raise RuntimeError('No gripper command subscriber')
                    gp.publish(Float64MultiArray(data=[float(target), float(speed)]))
                    sent, stable_since, anchor = True, now, g
                if sent:
                    if g < g0 - .02:
                        raise RuntimeError('Jaw closed while opening')
                    if abs(g - anchor) > .003:
                        stable_since, anchor = now, g
                    if g >= target - .03 and now - stable_since >= .5:
                        result = g
                        break
                    if elapsed >= timeout + 1.:
                        raise RuntimeError('Jaw did not open; inspect manually')
                time.sleep(max(0., .005 - (time.monotonic() - now)))
            if result is None:
                raise RuntimeError('Open stage interrupted')
        finally:
            try:
                if self.active:
                    try:
                        self.request('external-control/stop', {})
                    except Exception as exc:
                        raise RuntimeError('STOP NOT CONFIRMED; use hardware emergency stop') from exc
                    finally:
                        self.active = False
            finally:
                self.node.destroy_publisher(gp)
                self.node.destroy_publisher(self.pub)
                self.pub = None
        return result


def pose_to_T(p):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]).as_matrix()
    T[:3, 3] = [p.position.x, p.position.y, p.position.z]
    return T


def stage_curve(traj, stage, speed_scale):
    """Linear interpolation of the dense planned samples of one stage, time-scaled."""
    ids = np.flatnonzero(traj.stage == stage)
    if stage > 0:  # include the previous stage's last sample so the curve starts where the arm is
        ids = np.r_[ids[0] - 1, ids]
    t = (traj.time[ids] - traj.time[ids[0]]) / speed_scale
    q = traj.q[ids]
    duration = float(t[-1])

    def curve(s):
        s = float(np.clip(s, 0., duration))
        return np.array([np.interp(s, t, q[:, j]) for j in range(q.shape[1])])
    return curve, duration


def gate(node, phrase):
    try:  # drop keys pressed earlier, so a stray Enter typed during a move cannot approve the next one
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except Exception:
        pass
    print((phrase + ': press Enter to continue; any other input aborts:') if phrase else
          'Press Enter to continue; any other input aborts:', flush=True)
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=.05)
        if select.select([sys.stdin], [], [], 0)[0]:
            line = sys.stdin.readline()
            if not line or line.strip() not in ('', phrase):  # Enter (or the old typed word)
                raise RuntimeError('Operator aborted; no further stage')
            return
    raise RuntimeError('ROS stopped')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--velocity', type=float, default=.15, help='planning joint velocity cap (rad/s)')
    parser.add_argument('--acceleration', type=float, default=.30)
    parser.add_argument('--speed-scale', type=float, default=.5, help='execution time scaling (0 < s <= 1)')
    parser.add_argument('--gripper-speed', type=float, default=.1)
    parser.add_argument('--open-target', type=float, default=1.0)
    parser.add_argument('--urdf', default='urdf/cell_robotiq.urdf')
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--topic', default='/place/base_waypoints')
    parser.add_argument('--timeout', type=float, default=10.)
    a = parser.parse_args()
    limits = MotionLimits(a.velocity, a.acceleration, a.speed_scale)
    if a.execute and not sys.stdin.isatty():
        parser.error('Physical execution requires an interactive terminal')
    with open(a.config) as f:
        cfg = yaml.safe_load(f)['arms']

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node('full_place')
    try:
        # 1. waypoints from place_planner.py run (latched)
        got = {}
        node.create_subscription(PoseArray, a.topic, lambda m: got.update(msg=m),
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        node.create_subscription(String, '/place/status', lambda m: got.update(status=m.data),
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        c = PlaceController(node, cfg, {})
        end = time.monotonic() + a.timeout
        while rclpy.ok() and time.monotonic() < end and 'msg' not in got:
            rclpy.spin_once(node, timeout_sec=.05)
        if 'msg' not in got:
            raise RuntimeError(f'No {a.topic}. Is "python3 calibration/place_planner.py run" running?')
        msg = got['msg']
        if msg.header.frame_id != 'arm_b_base' or len(msg.poses) != 3:
            raise RuntimeError('Expected 3 poses (pre, place, retreat) in arm_b_base')
        targets = [pose_to_T(p) for p in msg.poses]

        # 2. current state of both arms and grippers = reference for the controller checks
        for _ in range(60):
            rclpy.spin_once(node, timeout_sec=.05)
        state = {}
        for arm in ('arm_a', 'arm_b'):
            q, g = c.snapshot(arm)
            for i, v in enumerate(q):
                state[f'{PREFIX}{arm}_joint{i}'] = float(v)
            state[f'{PREFIX}{arm}_gripper_width_joint'] = float(g)
        c.frozen = state
        q0, jaw = c.reference('arm_b')
        print(f'Arm B now (deg): {np.round(np.degrees(q0), 1).tolist()}, jaw {jaw:.3f}', flush=True)
        if jaw > .95:
            print('WARNING: gripper looks open. Is the cover in the hand?', flush=True)
        status = got.get('status', 'no /place/status (old place_planner?)')
        print(f'Place target: {status}', flush=True)
        if 'UNDECIDED' in status or 'WARNING' in status:
            print('WARNING: the flip was not decided automatically. Check the cover direction at the hover; '
                  'if it is turned 180 deg, abort and restart place_planner with --flip.', flush=True)

        # 3. plan (Chaewon's planner: joint move, then straight Cartesian down and up)
        model = RobotKinematics(a.urdf, 'arm_b_base', 'arm_b_tcp')
        limits.check_urdf(a.urdf, model.names)
        traj = TrajectoryPlanner(model, a.velocity, a.acceleration).plan(q0, targets)
        names = ('to place_pre', 'descent', 'retreat')
        curves = [stage_curve(traj, s, a.speed_scale) for s in range(3)]
        pre_z = targets[0][2, 3]
        tcp_z0 = traj.tcp[traj.stage == 0][:, 2, 3]
        for s, (curve, d) in enumerate(curves):
            print(f'{names[s]:>13}: {d:5.1f} s, end joints (deg) {np.round(np.degrees(curve(d)), 1).tolist()}', flush=True)
        dq = np.degrees(np.max(np.abs(curves[0][0](curves[0][1]) - q0)))
        print(f'stage 0: largest joint travel {dq:.1f} deg; lowest TCP on the way {1000 * (tcp_z0.min() - pre_z):+.0f} mm '
              'relative to place_pre (negative = dips below it)', flush=True)
        if tcp_z0.min() < pre_z - .05:
            print('WARNING: the joint move dips more than 5 cm below place_pre. Move the arm higher first.', flush=True)
        print('NOT collision checked. Watch arm_a, the engine and cables.', flush=True)
        if not a.execute:
            print('READ ONLY (no --execute). No robot commands.', flush=True)
            return

        # 4. execute
        gate(node, '')
        c.acquire()
        print('Preflight passed.', flush=True)
        c.move(*curves[0])
        print('At place_pre (10 cm above the seat).', flush=True)
        c.set_start(curves[1][0](0.), jaw)
        c.acquire()
        gate(node, 'DESCEND')
        c.move(*curves[1])
        print('Descent done. Check the cover sits flat on the rim, holes lined up.', flush=True)
        c.set_start(curves[1][0](curves[1][1]), jaw)
        c.acquire()
        gate(node, 'OPEN')
        g = c.open_jaw(a.open_target, a.gripper_speed)
        print(f'Gripper open ({g:.3f}).', flush=True)
        c.set_start(curves[2][0](0.), g)
        c.acquire()
        gate(node, '')
        c.move(*curves[2])
        print('Retreat done. Place complete.', flush=True)
    except KeyboardInterrupt:
        print('Interrupted. No further stages commanded; inspect robot.', flush=True)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
