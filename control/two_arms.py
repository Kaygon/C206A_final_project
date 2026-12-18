"""Two-arm helpers for tasks.handover: drive arm A with the same (tested) controller, and keep the arms apart.

Arm A controller: TrajectoryController / FollowController command arm_b and freeze arm_a. Giving them the
config with the two arms swapped makes them command the real arm A and freeze the real arm B, with every
check unchanged (fresh feedback, tracking, the frozen arm must not move, 50 ms loop). Only ONE arm moves at a
time in tasks.handover.

ArmBoxes: the two arms' collision boxes from the URDF (Chaewon's CollisionChecker: one box per collision
mesh, in that link's frame), as oriented boxes in world. clear(state) = no box of arm A within `margin` of a
box of arm B (separating-axis test). path_clear checks samples of a joint path of one arm against the other
arm standing still. Boxes enclose the meshes, so this is conservative between the arms; it is NOT a check
against the table, the engine, the frame or a person.
"""
import numpy as np

from control.follow_controller import FollowController
from motion_planning.collision_checker import CollisionChecker

PREFIX = 'sb_shoulder45_bimanual_'


def swap_name(k):
    return k.replace('_arm_a_', '_arm_@_').replace('_arm_b_', '_arm_a_').replace('_arm_@_', '_arm_b_')


def arm_a_controller(node, cfg):
    """FollowController that moves the REAL arm A (its 'arm_b' is arm A). Set .frozen with set_state()."""
    c = FollowController(node, {'arm_a': cfg['arm_b'], 'arm_b': cfg['arm_a']}, {})
    c.swapped = True  # for control.one_arm: this controller's 'arm_b' is the real arm A
    return c


def set_state(c, state, swapped=False):
    """Reference (frozen) joints of a controller = the real current state (dict of real joint names)."""
    c.frozen = {swap_name(k) if swapped else k: float(v) for k, v in state.items()
                if k.startswith(PREFIX + 'arm_')}


class ArmBoxes:
    def __init__(self, urdf, margin=0.03):
        names = [f'{PREFIX}{arm}_joint{i}' for arm in ('arm_a', 'arm_b') for i in range(6)]
        self.ch = CollisionChecker(urdf, names)
        self.margin = margin
        arm_of = {}
        for p, c, j, T, a in self.ch.ordered:
            n = j.get('name')
            arm_of[c] = arm_of.get(p) or ('arm_a' if n.startswith(PREFIX + 'arm_a_joint') else
                                          'arm_b' if n.startswith(PREFIX + 'arm_b_joint') else None)
        self.parts = {arm: [] for arm in ('arm_a', 'arm_b')}
        for name, i, T, v in self.ch.parts:
            arm = arm_of.get(name)
            if arm:
                lo, hi = v.min(0), v.max(0)
                self.parts[arm].append((name, T, (lo + hi) / 2, (hi - lo) / 2))
        # overhead frame: the cell's fixed collision parts whose bottom is above 0.9 m (beams, top plate), as
        # world boxes. The URDF frame is fixed, so any state gives the same boxes.
        st = {f'{PREFIX}{a}_{j}': 0. for a in ('arm_a', 'arm_b') for j in
              [f'joint{i}' for i in range(6)] + ['gripper_width_joint']}
        try:
            F = self.ch.transforms(st)
        except KeyError:
            F = None
        self.frame = []
        for name, i, T, v in self.ch.parts if F is not None else []:
            if self.ch.moving[name] or arm_of.get(name):
                continue
            A = F[name] @ T
            p = v @ A[:3, :3].T + A[:3, 3]
            lo, hi = p.min(0), p.max(0)
            if lo[2] > .9:
                self.frame.append((f'{name}#{i}', (lo + hi) / 2, (hi - lo) / 2))

    def boxes(self, state, arm):
        F = self.ch.transforms(state)
        R, c, h, n = [], [], [], []
        for name, T, ctr, half in self.parts[arm]:
            A = F[name] @ T
            R.append(A[:3, :3])
            c.append(A[:3, :3] @ ctr + A[:3, 3])
            h.append(half)
            n.append(name)
        return np.array(R), np.array(c), np.array(h), n

    @staticmethod
    def _hits(Ri, ci, hi, Rb, cb, hb):
        """Separating-axis test of one box (Ri, ci, hi) against many boxes (Rb, cb, hb). Bool per box."""
        d = cb - ci                                             # (nb,3)
        axes = [Ri[:, k] for k in range(3)]
        hit = np.ones(len(cb), bool)
        for k in range(3):                                      # box i's axes
            ax = Ri[:, k]
            rb = np.sum(hb * np.abs(np.einsum('nij,i->nj', Rb, ax)), axis=1)
            hit &= np.abs(d @ ax) <= hi[k] + rb
        for k in range(3):                                      # the other boxes' axes
            axb = Rb[:, :, k]                                   # (nb,3)
            ra = np.abs(axb @ Ri) @ hi
            hit &= np.abs(np.sum(d * axb, axis=1)) <= ra + hb[:, k]
        for p in range(3):                                      # cross products
            for k in range(3):
                ax = np.cross(axes[p], Rb[:, :, k])
                nrm = np.linalg.norm(ax, axis=1)
                ok = nrm > 1e-9
                ax = np.where(ok[:, None], ax / np.maximum(nrm, 1e-12)[:, None], 0.)
                ra = np.abs(ax @ Ri) @ hi
                rb = np.sum(hb * np.abs(np.einsum('nij,ni->nj', Rb, ax)), axis=1)
                hit &= ~ok | (np.abs(np.sum(d * ax, axis=1)) <= ra + rb)
        return hit

    def gap_pairs(self, state, margin=None):
        """Pairs (arm A part, arm B part) whose boxes come within margin (m). Empty = clear."""
        m = self.margin if margin is None else margin
        Ra, ca, ha, na = self.boxes(state, 'arm_a')
        Rb, cb, hb, nb = self.boxes(state, 'arm_b')
        ha, hb = ha + m / 2, hb + m / 2
        # quick pre-filter (same result): two boxes can only touch if their bounding spheres do. Most part pairs
        # are far apart, so the exact separating-axis test runs on a few pairs only (keeps the 50 ms
        # streaming loop's live gap check short on a busy Jetson).
        near = (np.linalg.norm(ca[:, None, :] - cb[None, :, :], axis=2)
                <= np.linalg.norm(ha, axis=1)[:, None] + np.linalg.norm(hb, axis=1)[None, :])
        out = []
        for i in np.flatnonzero(near.any(axis=1)):
            js = np.flatnonzero(near[i])
            hit = self._hits(Ra[i], ca[i], ha[i], Rb[js], cb[js], hb[js])
            out += [(na[i], nb[j]) for j in js[hit]]
        return out

    def clear(self, state, margin=None):
        return not self.gap_pairs(state, margin)

    def top(self, state, arm):
        """Highest point of `arm`'s collision boxes (world z, m) and the part it is on."""
        R, c, h, n = self.boxes(state, arm)
        tops = c[:, 2] + np.sum(np.abs(R[:, 2, :]) * h, axis=1)
        k = int(np.argmax(tops))
        return float(tops[k]), n[k]

    def frame_hits(self, state, arm, margin):
        """{(arm part, frame part): top z of that arm part} for boxes that come within margin (m)."""
        if not self.frame:
            return {}
        R, c, h, n = self.boxes(state, arm)
        tops = c[:, 2] + np.sum(np.abs(R[:, 2, :]) * h, axis=1)
        fc = np.array([f[1] for f in self.frame])
        fh = np.array([f[2] for f in self.frame]) + margin / 2
        fR = np.repeat(np.eye(3)[None], len(fc), axis=0)
        out = {}
        for i in range(len(n)):
            for j in np.flatnonzero(self._hits(R[i], c[i], h[i] + margin / 2, fR, fc, fh)):
                out[(n[i], self.frame[j][0])] = float(tops[i])
        return out

    def ceiling_problem(self, qs, arm, state, margin=.03, every=2):
        """Does any part of `arm` (joint path qs) come within `margin` of the overhead frame (beams at 0.965 m,
        incl. the centre beam between the arms, and the top plate)? The boxes enclose the meshes loosely, so an
        arm can START that close (arm A's taught pose under the side beam): such a part may then stay near that
        beam only if it does not rise more than 5 mm. Text, or None if fine."""
        if not self.frame:
            return 'no overhead frame parts found in the URDF; not moving'
        st = dict(state)
        idx = list(range(0, len(qs), every)) + [len(qs) - 1]
        st.update({f'{PREFIX}{arm}_joint{i}': float(v) for i, v in enumerate(qs[0])})
        near0 = self.frame_hits(st, arm, margin)
        for k in idx:
            st.update({f'{PREFIX}{arm}_joint{i}': float(v) for i, v in enumerate(qs[k])})
            for (part, beam), z in sorted(self.frame_hits(st, arm, margin).items()):
                z0 = near0.get((part, beam))
                if z0 is not None and z <= z0 + .005:
                    continue
                what = f'rises {1000 * (z - z0):.0f} mm while under' if z0 is not None else \
                    f'would come within {margin * 1000:.0f} mm of'
                return (f'{arm} {part.replace(PREFIX, "")} {what} the overhead frame ({beam}) at '
                        f'{100 * k / max(len(qs) - 1, 1):.0f}% of the move (part top {z * 1000:.0f} mm)')
        return None

    def path_problem(self, qs, arm, state, every=4, margin=None):
        """First joint sample of `arm` (path qs, (N,6)) that comes near the other arm, as text; None if clear."""
        st = dict(state)
        idx = list(range(0, len(qs), every)) + [len(qs) - 1]
        for k in idx:
            st.update({f'{PREFIX}{arm}_joint{i}': float(v) for i, v in enumerate(qs[k])})
            pairs = self.gap_pairs(st, margin)
            if pairs:
                return (f'{arm} would come within {(self.margin if margin is None else margin) * 100:.0f} cm of the '
                        f'other arm at {100 * k / max(len(qs) - 1, 1):.0f}% of the move ({pairs[0][0]} / {pairs[0][1]})')
        return None


# --------------------------------------------------------------------------- both arms at once (option 2)
import collections  # noqa: E402
import json  # noqa: E402
import select  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import urllib.request  # noqa: E402

import rclpy  # noqa: E402
from rclpy.qos import QoSProfile, ReliabilityPolicy  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402

from control.follow_controller import drain, quiet_gc, servo_step  # noqa: E402


class DualController(FollowController):
    """Streams BOTH arms in one loop: arm B follows a moving goal (servo, as FollowController.servo) or a curve,
    while arm A runs its own planned curve. Same checks per arm (fresh feedback, on its commanded path within
    0.03 rad, jaws unchanged, 50 ms loop), plus every `box_every` ticks the two arms' COMMANDED poses must stay
    `boxes.margin` apart (collision boxes). If they don't, both stop: arm B brakes on its own, arm A's curve is
    slowed to a stop along its path (time scaling), and the result is 'arms too close'. When arm B is done
    normally, arm A still finishes its curve before the session ends.
    Both external-control sessions are started before and stopped after, whatever happens."""

    def request_arm(self, arm, endpoint, body):
        a = self.cfg[arm]
        req = urllib.request.Request(a['url'].rstrip('/') + '/api/v1/' + endpoint, data=json.dumps(body).encode(),
                                     method='POST', headers={'Authorization': 'Bearer ' + a['token'],
                                                             'robot_kind': 'live', 'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=3) as r:
            return r.read()

    def check_arm(self, arm, recent, initial):
        q, g = self.snapshot(arm)
        ref, grip = self.reference(arm)
        if abs(g - grip) > .01:
            raise RuntimeError('Gripper state changed ' + arm)
        if initial:
            if np.max(np.abs(q - ref)) > .003:
                raise RuntimeError('Configuration changed before the start ' + arm)
        else:
            err = np.min(np.max(np.abs(np.atleast_2d(recent) - q), axis=1))
            if err > .03:
                raise RuntimeError(f'Tracking error {arm} ({err:.3f} rad off the commanded path)')

    def pair(self, goal_fn, done_fn, curve_a, dur_a, boxes, base_state, vmax=.3, amax=.6, kp=2.5, vlin=None,
             fk=None, max_time=180., lower=None, upper=None, box_every=8, on_a_done=None, enter_aborts=True):
        """goal_fn/done_fn as FollowController.servo (arm B). curve_a(t)->q, dur_a: arm A's planned path.
        base_state: joint dict for the box check (the two arms' joints are overwritten with the commands).
        on_a_done(): called once when arm A has reached the end of its curve (e.g. start its camera job).
        Returns (result, q_b, q_a)."""
        PFX = 'sb_shoulder45_bimanual_'
        self.max_rate = max(self.max_rate or 0., vmax)
        for arm in ('arm_a', 'arm_b'):
            self.check_arm(arm, None, True)
        qb0, _ = self.reference('arm_b')
        qa0, _ = self.reference('arm_a')
        if np.max(np.abs(curve_a(0.) - qa0)) > .003:
            raise RuntimeError('arm A curve does not start where arm A is')
        qb, vb, qa = qb0.copy(), np.zeros(6), qa0.copy()
        pubs = {}
        for arm in ('arm_a', 'arm_b'):
            topic = self.arms[arm].prefix + '/external/joints'
            pubs[arm] = self.node.create_publisher(JointState, topic, QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
            if self.node.count_publishers(topic) > 1:
                for p in pubs.values():
                    self.node.destroy_publisher(p)
                raise RuntimeError('Another command publisher exists ' + arm)
        started, result, t_brake, settled = [], None, None, 0
        tau, rate, a_done = 0., 1., False   # arm A: position along its curve (s) and time scale (1 = as planned)
        stop_a = False                      # safety stop: arm A slows to a stop too (else it finishes its curve)
        st = dict(base_state)

        def pub(arm, q):
            m = JointState()
            m.header.stamp = self.node.get_clock().now().to_msg()
            m.name = [f'joint{i}' for i in range(6)]
            m.position = list(map(float, q))
            pubs[arm].publish(m)
        quiet_gc()
        try:
            for arm in ('arm_b', 'arm_a'):
                self.request_arm(arm, 'external-control/start', {'controlledBy': 'rosJazzy', 'streamType': 'joints'})
                started.append(arm)
            self.active = True
            drain(self.node, .04, 400)  # the start requests take time: fresh feedback of both arms before the 1st check
            start = previous = time.monotonic()
            rec = {'arm_a': collections.deque([(start, qa.copy())]), 'arm_b': collections.deque([(start, qb.copy())])}
            hb, tick = self.hold_before, 0
            while rclpy.ok():
                now = time.monotonic()
                t, dt = now - start, now - previous
                if dt > .05:
                    raise RuntimeError('Streaming loop missed 50 ms deadline')
                previous = now
                drain(self.node)
                for arm in rec:
                    while len(rec[arm]) > 1 and now - rec[arm][0][0] > self.track_lag_s:
                        rec[arm].popleft()
                    self.check_arm(arm, np.array([r[1] for r in rec[arm]]), t < min(hb, 1.))
                goal = qb
                if t >= hb and result is None:
                    if enter_aborts and select.select([sys.stdin], [], [], 0)[0]:
                        sys.stdin.readline()
                        result = 'abort'
                    elif t > hb + max_time:
                        result = 'timeout'
                    else:
                        g = goal_fn(qb, t - hb)
                        goal = qb if g is None else np.asarray(g, float)
                        result = done_fn(qb, vb, goal, t - hb)
                        if result is not None:
                            goal = qb
                    stop_a = result in ('abort', 'timeout')
                if result is not None and t_brake is None:
                    t_brake = now
                # arm B
                qb_next, vb = servo_step(qb, vb, goal, dt, vmax, amax, kp)
                if vlin is not None and fk is not None and dt > 0:
                    s = np.linalg.norm(fk(qb_next)[:3, 3] - fk(qb)[:3, 3]) / dt
                    if s > vlin:
                        vb *= vlin / s
                        qb_next = qb + vb * dt
                if lower is not None and (np.any(qb_next < lower) or np.any(qb_next > upper)):
                    qb_next, vb = qb, np.zeros(6)
                    result, stop_a = result or 'joint limit', True
                # arm A: along its curve; after a stop request the time scale ramps to 0 over ~0.5 s
                if t >= hb:
                    rate = max(0., rate - 2. * dt) if stop_a else rate
                    tau = min(dur_a, tau + rate * dt)
                qa_next = curve_a(tau)
                if not a_done and tau >= dur_a:
                    a_done = True
                    if on_a_done is not None:
                        on_a_done()
                cap = max(.004, 1.5 * max(vmax, self.max_rate) * dt)
                if np.max(np.abs(qb_next - qb)) > cap or np.max(np.abs(qa_next - qa)) > cap:
                    raise RuntimeError('Command increment too large')
                tick += 1
                if result is None and tick % box_every == 0:
                    st.update({f'{PFX}arm_b_joint{i}': float(v) for i, v in enumerate(qb_next)})
                    st.update({f'{PFX}arm_a_joint{i}': float(v) for i, v in enumerate(qa_next)})
                    pairs = boxes.gap_pairs(st)
                    if pairs:
                        result = f'arms too close ({pairs[0][0]} / {pairs[0][1]})'
                        t_brake, stop_a = now, True
                qb, qa = qb_next, qa_next
                pub('arm_b', qb)
                pub('arm_a', qa)
                rec['arm_b'].append((now, qb.copy()))
                rec['arm_a'].append((now, qa.copy()))
                a_still = tau >= dur_a or rate == 0.
                if t_brake is not None and a_still and np.max(np.abs(vb)) < 1e-4:
                    err = max(np.max(np.abs(self.snapshot('arm_b')[0] - qb)), np.max(np.abs(self.snapshot('arm_a')[0] - qa)))
                    settled = settled + 1 if err <= .0008 else 0
                    if settled >= 20 or now - t_brake > 5.:
                        break
                time.sleep(max(0., .005 - (time.monotonic() - now)))
            if not rclpy.ok():
                raise RuntimeError('ROS shutdown during execution')
        finally:
            errors = []
            for arm in reversed(started):
                try:
                    self.request_arm(arm, 'external-control/stop', {})
                except Exception as exc:
                    errors.append((arm, exc))
            self.active = False
            for p in pubs.values():
                self.node.destroy_publisher(p)
            if errors:
                self.node.get_logger().error('STOP REQUEST FAILED: use hardware emergency stop immediately')
                raise RuntimeError(f'Stop not confirmed for {[e[0] for e in errors]}') from errors[0][1]
        return result, qb, qa
