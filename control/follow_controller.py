"""Arm B following a moving target (tasks.handover): one external-control session that streams joint commands
towards a joint goal that can change every tick. Same feedback checks as TrajectoryController.run
(tracking error, arm A and both jaws unchanged, fresh feedback, 50 ms loop deadline). Nothing moves on import.

Motion: per joint, velocity towards the goal = kp * error, capped by vmax and by what can still stop in time
(sqrt(2 * amax * |error|)), changed by at most amax * dt per tick; TCP speed capped at vlin. So a goal that jumps
gives a smooth start and a smooth stop, never a step. When done_fn returns a result (or on Enter / timeout) the arm
brakes to a stop on its own (goal = where it is) and waits until it has settled before the session ends.
"""
import collections
import select
import sys
import time

import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState

from control import one_arm
from control.trajectory_controller import quiet_gc
from tasks.full_place import PlaceController


def drain(node, budget_s=.002, max_n=48):
    """Handle the waiting callbacks, not just one. rclpy.spin_once runs ONE callback, but tasks.handover has ~18
    feedback subscriptions at 200 Hz on this node (each controller keeps its own: arm B, arm A, both arms) plus
    /joint_states and the tracker. One callback per 5 ms tick let some of them go > 0.3 s without an update, and
    after the external-control start request(s) the first tick saw stale feedback: 'Stale gripper feedback arm_a',
    'Stale external joint feedback arm_a', 'Missing/stale hardware joint feedback' (12/11 runs). Bounded by
    budget_s so the loop keeps its 5 ms tick."""
    end = time.monotonic() + budget_s
    for _ in range(max_n):
        rclpy.spin_once(node, timeout_sec=0)
        if time.monotonic() >= end:
            break


def servo_step(q, v, goal, dt, vmax, amax, kp):
    """One tick of the follower. q, v, goal (6,) -> (q_next, v_next). Pure, for tests."""
    err = goal - q
    v_des = np.clip(kp * err, -vmax, vmax)
    v_des = np.sign(v_des) * np.minimum(np.abs(v_des), np.sqrt(2 * amax * np.abs(err)))
    v = v + np.clip(v_des - v, -amax * dt, amax * dt)
    return q + v * dt, v


class FollowController(PlaceController):
    def servo(self, goal_fn, done_fn, vmax=.3, amax=.6, kp=2.5, vlin=None, fk=None, max_time=180.,
              lower=None, upper=None, enter_aborts=True):
        """Stream arm B towards goal_fn's (moving) joint goal until done_fn returns something.

        goal_fn(q_cmd, t) -> (6,) goal, or None = stop here. Called every tick: keep it cheap unless new data came.
        done_fn(q_cmd, v, goal, t) -> None to go on, or a result. Then the arm brakes and settles, and
        servo returns (result, q_final). Enter in the terminal -> 'abort'; max_time -> 'timeout'.
        fk(q) -> 4x4 TCP pose, for the vlin (m/s) cap. lower/upper: joint limits (rad).
        """
        self.max_rate = max(self.max_rate or 0., vmax)  # feedback-disagreement tolerance grows with speed
        self.verify(initial=True)
        one_arm.require_alone(self)  # one arm at a time
        guard = one_arm.GapGuard(self, vmax)
        q0, _ = self.reference('arm_b')
        q, v = q0.copy(), np.zeros(6)
        topic = self.arms['arm_b'].prefix + '/external/joints'
        self.pub = self.node.create_publisher(JointState, topic, QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
        if self.node.count_publishers(topic) > 1:
            self.node.destroy_publisher(self.pub); self.pub = None
            raise RuntimeError('Another command publisher exists')
        try:
            import termios
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
        except Exception:
            pass
        result, settled, t_brake = None, 0, None
        quiet_gc()
        try:
            self.active = True
            self.request('external-control/start', {'controlledBy': 'rosJazzy', 'streamType': 'joints'})
            drain(self.node, .04, 400)  # fresh feedback after the start request, before the first check
            start = previous = time.monotonic()
            recent = collections.deque([(start, q.copy())])
            hb = self.hold_before
            while rclpy.ok():
                now = time.monotonic()
                t, dt = now - start, now - previous
                if dt > .05:
                    raise RuntimeError('Streaming loop missed 50 ms deadline')
                previous = now
                drain(self.node)
                while len(recent) > 1 and now - recent[0][0] > self.track_lag_s:
                    recent.popleft()
                self.verify(np.array([r[1] for r in recent]), initial=t < min(hb, 1.))
                guard.tick()
                goal = q
                if t >= hb and result is None:
                    if enter_aborts and select.select([sys.stdin], [], [], 0)[0]:
                        sys.stdin.readline()
                        result = 'abort'
                    elif t > hb + max_time:
                        result = 'timeout'
                    else:
                        g = goal_fn(q, t - hb)
                        goal = q if g is None else np.asarray(g, float)
                        result = done_fn(q, v, goal, t - hb)
                        if result is not None:
                            goal = q
                if result is not None and t_brake is None:
                    t_brake = now
                q_next, v = servo_step(q, v, goal, dt, vmax, amax, kp)
                if vlin is not None and fk is not None and dt > 0:
                    s = np.linalg.norm(fk(q_next)[:3, 3] - fk(q)[:3, 3]) / dt
                    if s > vlin:
                        v *= vlin / s
                        q_next = q + v * dt
                if lower is not None and (np.any(q_next < lower) or np.any(q_next > upper)):
                    q_next, v = q, np.zeros(6)
                    if result is None:
                        result = 'joint limit'
                step_cap = max(.004, 1.5 * vmax * dt)
                if np.max(np.abs(q_next - q)) > step_cap:
                    raise RuntimeError('Command increment too large')
                q = q_next
                self.publish(q)
                recent.append((now, q.copy()))
                if t_brake is not None and np.max(np.abs(v)) < 1e-4:
                    err = np.max(np.abs(self.snapshot('arm_b')[0] - q))
                    settled = settled + 1 if err <= .0008 else 0
                    if settled >= 20 or now - t_brake > 4.:
                        break
                time.sleep(max(0., .005 - (time.monotonic() - now)))
            if not rclpy.ok():
                raise RuntimeError('ROS shutdown during execution')
            actual, _ = self.snapshot('arm_b')
            self.end_error = float(np.max(np.abs(actual - q)))
            if self.end_error > .005:
                raise RuntimeError(f'Arm did not settle ({self.end_error:.4f} rad from the last command)')
        finally:
            if self.active:
                try:
                    self.request('external-control/stop', {})
                except Exception as exc:
                    self.node.get_logger().error('STOP REQUEST FAILED: use hardware emergency stop immediately')
                    raise RuntimeError('Stop not confirmed') from exc
                finally:
                    self.active = False
            if self.pub is not None:
                self.node.destroy_publisher(self.pub)
                self.pub = None
        return result, q

    def close_watch(self, target, speed, window, stall_s=.8, timeout=10.):
        """Close the jaw at the held arm pose (like RemainingController.close) but give up AT ONCE if the jaw
        stops wider than the plate (window[1]: something else between the fingers, e.g. a finger) or narrower
        than it (missed). The caller opens the jaw again on any error. Returns the jaw value."""
        from std_msgs.msg import Float64MultiArray
        self.verify(initial=True)
        one_arm.require_alone(self)  # one arm at a time
        q0, g0 = self.reference('arm_b')
        if not 0 <= target < g0 or not 0 < speed <= .2 or not target <= window[0] <= window[1] < g0:
            raise ValueError('Invalid close parameters')
        prefix = self.arms['arm_b'].prefix
        jt, gt = prefix + '/external/joints', prefix + '/external/gripper'
        self.pub = self.node.create_publisher(JointState, jt, QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
        gp = self.node.create_publisher(Float64MultiArray, gt, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
        sent, result = False, None
        quiet_gc()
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
                drain(self.node)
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
                    if abs(g - anchor) > .003:
                        stable_since, anchor = now, g
                    still = now - stable_since
                    if window[0] <= g <= window[1] and still >= stall_s and elapsed >= self.hold_before + 1.:
                        result = g
                        break
                    if g > window[1] and still >= stall_s and g < g0 - .02:
                        raise RuntimeError(f'jaw stopped at {g:.3f}, wider than the plate (> {window[1]}): '
                                           'something else is between the fingers')
                    if g < window[0] and still >= stall_s:
                        raise RuntimeError(f'jaw closed to {g:.3f} (< {window[0]}): missed the plate')
                    if elapsed >= timeout:
                        raise RuntimeError(f'jaw did not settle (at {g:.3f})')
                time.sleep(max(0., .005 - (time.monotonic() - now)))
            if result is None:
                raise RuntimeError('Gripper stage interrupted')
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
