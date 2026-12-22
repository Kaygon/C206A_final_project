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
        self.tree = {arm: self._tree(arm_of, arm) for arm in ('arm_a', 'arm_b')}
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

    # The checks below run over whole joint paths at once (numpy arrays over the samples). The results are the same as
    # one sample at a time with CollisionChecker.transforms; that took 0.5-0.8 s per path (12/21: arm B's and arm A's
    # moves waited 10-30 s in total for it on the Jetson), this takes a few ms.
    def _tree(self, arm_of, arm):
        """The links of one arm in order: (link, parent or None, fixed transform in front of the joint, joint)."""
        fixed, steps = {self.ch.world: np.eye(4)}, []
        for p, c, j, T, a in self.ch.ordered:
            if arm_of.get(c) != arm:
                if j.get('type') == 'fixed' and p in fixed:
                    fixed[c] = fixed[p] @ T
                continue
            m, typ = j.find('mimic'), j.get('type')
            joint = None
            if typ == 'revolute':
                K = np.array([[0., -a[2], a[1]], [a[2], 0., -a[0]], [-a[1], a[0], 0.]])
                joint = [True, K, K @ K]
            elif typ == 'prismatic':
                joint = [False, a, None]
            elif typ != 'fixed':
                raise ValueError(f'Unsupported joint {typ}')
            if joint is not None:
                joint += [j.get('name'), 1., 0.] if m is None else \
                    [m.get('joint'), float(m.get('multiplier', '1')), float(m.get('offset', '0'))]
            if arm_of.get(p) != arm:  # first joint of the arm: its parent does not move
                steps.append((c, None, fixed[p] @ T, joint))
            else:
                steps.append((c, p, T, joint))
        return steps

    def boxes_along(self, qs, arm, state):
        """Collision boxes of one arm at every joint vector of qs (N,6): R (N,parts,3,3), centres (N,parts,3) in world,
        half sizes (parts,3), names. The jaw comes from `state`."""
        qs = np.asarray(qs, float).reshape(-1, 6)
        own = {f'{PREFIX}{arm}_joint{i}': qs[:, i] for i in range(6)}
        F = {}
        for link, parent, T, joint in self.tree[arm]:
            A = T[None] if parent is None else F[parent] @ T
            if joint is not None:
                turns, K, K2, name, k, off = joint
                x = np.asarray(own[name] if name in own else float(state[name]), float) * k + off
                x = np.broadcast_to(x, (len(qs),))
                if not np.isfinite(x).all():
                    raise ValueError('Nonfinite joint state')
                M = np.zeros((len(qs), 4, 4))
                M[:, range(4), range(4)] = 1.
                if turns:
                    M[:, :3, :3] += np.sin(x)[:, None, None] * K + (1. - np.cos(x))[:, None, None] * K2
                else:
                    M[:, :3, 3] = x[:, None] * K
                A = A @ M
            F[link] = A
        n = len(self.parts[arm])
        R, c = np.empty((len(qs), n, 3, 3)), np.empty((len(qs), n, 3))
        for k, (name, T, ctr, _) in enumerate(self.parts[arm]):
            A = F[name] @ T
            R[:, k] = A[:, :3, :3]
            c[:, k] = A[:, :3, :3] @ ctr + A[:, :3, 3]
        return R, c, np.array([p[3] for p in self.parts[arm]]), [p[0] for p in self.parts[arm]]

    def boxes(self, state, arm):
        q = [float(state[f'{PREFIX}{arm}_joint{i}']) for i in range(6)]
        R, c, h, n = self.boxes_along([q], arm, state)
        return R[0], c[0], h, n

    @staticmethod
    def _touch(Ra, ca, ha, Rb, cb, hb):
        """Separating-axis test of box a[k] against box b[k], for all k at once (R (n,3,3), centre, half size (n,3)).
        True where the two boxes touch."""
        R = np.einsum('nji,njk->nik', Ra, Rb)       # b's axes seen from a
        t = np.einsum('nji,nj->ni', Ra, cb - ca)
        A = np.abs(R)
        hit = np.all(np.abs(t) <= ha + np.einsum('nij,nj->ni', A, hb), axis=1)                         # a's axes
        hit &= np.all(np.abs(np.einsum('nj,njk->nk', t, R)) <= hb + np.einsum('nj,njk->nk', ha, A), axis=1)  # b's axes
        for i in range(3):                          # cross products of a's axis i with b's three axes
            j, k = (i + 1) % 3, (i + 2) % 3
            apart = np.abs(t[:, k, None] * R[:, j] - t[:, j, None] * R[:, k])
            reach = (ha[:, j, None] * A[:, k] + ha[:, k, None] * A[:, j]
                     + hb[:, [1, 2, 0]] * A[:, i][:, [2, 0, 1]] + hb[:, [2, 0, 1]] * A[:, i][:, [1, 2, 0]])
            hit &= np.all(apart <= reach + 1e-12, axis=1)
        return hit

    def _arm_hits(self, A, B, margin):
        """Touching pairs of two boxes_along results sampled together: (sample, part of A, part of B) arrays, in order."""
        (Ra, ca, ha, _), (Rb, cb, hb, _) = A, B
        ha, hb = ha + margin / 2, hb + margin / 2
        # two boxes can only touch if their bounding spheres do: the exact test runs on those pairs only
        gap2 = np.sum((ca[:, :, None, :] - cb[:, None, :, :]) ** 2, axis=3)
        s, i, j = np.nonzero(gap2 <= (np.linalg.norm(ha, axis=1)[:, None] + np.linalg.norm(hb, axis=1)[None, :]) ** 2)
        if len(s):
            keep = self._touch(Ra[s, i], ca[s, i], ha[i], Rb[s, j], cb[s, j], hb[j])
            s, i, j = s[keep], i[keep], j[keep]
        return s, i, j

    def gap_pairs(self, state, margin=None):
        """Pairs (arm A part, arm B part) whose boxes come within margin (m). Empty = clear."""
        out = [self.boxes_along([[float(state[f'{PREFIX}{arm}_joint{i}']) for i in range(6)]], arm, state)
               for arm in ('arm_a', 'arm_b')]
        _, i, j = self._arm_hits(*out, self.margin if margin is None else margin)
        return [(out[0][3][a], out[1][3][b]) for a, b in zip(i, j)]

    def first_gap(self, qs_a, qs_b, state, margin=None):
        """Both arms moving, sampled at the same times: (sample, arm A part, arm B part) of the first time their boxes
        come within margin, or None. One joint vector for an arm that stands still is enough."""
        n = max(len(qs_a), len(qs_b))
        out = []
        for qs, arm in ((qs_a, 'arm_a'), (qs_b, 'arm_b')):
            R, c, h, names = self.boxes_along(qs, arm, state)
            if len(R) == 1 and n > 1:
                R, c = np.broadcast_to(R, (n, *R.shape[1:])), np.broadcast_to(c, (n, *c.shape[1:]))
            out.append((R, c, h, names))
        s, i, j = self._arm_hits(*out, self.margin if margin is None else margin)
        return None if not len(s) else (int(s[0]), out[0][3][i[0]], out[1][3][j[0]])

    def clear(self, state, margin=None):
        return not self.gap_pairs(state, margin)

    def top(self, state, arm):
        """Highest point of `arm`'s collision boxes (world z, m) and the part it is on."""
        R, c, h, n = self.boxes(state, arm)
        tops = c[:, 2] + np.sum(np.abs(R[:, 2, :]) * h, axis=1)
        k = int(np.argmax(tops))
        return float(tops[k]), n[k]

    def _frame_hits(self, qs, arm, state, margin):
        """(sample, arm part, frame part) arrays of the boxes that come within margin of the overhead frame, in order,
        the top z of every arm part at every sample, and the part names."""
        R, c, h, n = self.boxes_along(qs, arm, state)
        tops = c[:, :, 2] + np.sum(np.abs(R[:, :, 2, :]) * h, axis=2)
        fc = np.array([f[1] for f in self.frame])
        fh = np.array([f[2] for f in self.frame]) + margin / 2
        h = h + margin / 2
        # the frame's boxes stand square in world: a part that is clear of one along x, y or z cannot touch it
        reach = np.einsum('snij,nj->sni', np.abs(R), h)
        near = np.all(np.abs(c[:, :, None, :] - fc) <= reach[:, :, None, :] + fh, axis=3)
        s, i, j = np.nonzero(near)
        if len(s):
            keep = self._touch(R[s, i], c[s, i], h[i], np.broadcast_to(np.eye(3), (len(s), 3, 3)), fc[j], fh[j])
            s, i, j = s[keep], i[keep], j[keep]
        return s, i, j, tops, n

    def frame_hits(self, state, arm, margin):
        """{(arm part, frame part): top z of that arm part} for boxes that come within margin (m)."""
        if not self.frame:
            return {}
        q = [float(state[f'{PREFIX}{arm}_joint{i}']) for i in range(6)]
        s, i, j, tops, n = self._frame_hits([q], arm, state, margin)
        return {(n[a], self.frame[b][0]): float(tops[0, a]) for a, b in zip(i, j)}

    def ceiling_problem(self, qs, arm, state, margin=.03, every=2):
        """Does any part of `arm` (joint path qs) come within `margin` of the overhead frame (beams at 0.965 m,
        incl. the centre beam between the arms, and the top plate)? The boxes enclose the meshes loosely, so an
        arm can START that close (arm A's taught pose under the side beam): such a part may then stay near that
        beam only if it does not rise more than 5 mm. Text, or None if fine."""
        if not self.frame:
            return 'no overhead frame parts found in the URDF; not moving'
        idx = [0] + list(range(0, len(qs), every)) + [len(qs) - 1]
        s, i, j, tops, n = self._frame_hits(np.asarray(qs, float)[idx], arm, state, margin)
        near0 = {(n[a], self.frame[b][0]): float(tops[0, a]) for k, a, b in zip(s, i, j) if k == 0}
        bad = []
        for k, a, b in zip(s, i, j):
            if bad and k > bad[0][0]:
                break
            part, beam, z = n[a], self.frame[b][0], float(tops[k, a])
            z0 = near0.get((part, beam))
            if z0 is None or z > z0 + .005:
                bad.append((k, part, beam, z, z0))
        if not bad:
            return None
        k, part, beam, z, z0 = min(bad, key=lambda v: v[:3])
        what = f'rises {1000 * (z - z0):.0f} mm while under' if z0 is not None else \
            f'would come within {margin * 1000:.0f} mm of'
        return (f'{arm} {part.replace(PREFIX, "")} {what} the overhead frame ({beam}) at '
                f'{100 * idx[k] / max(len(qs) - 1, 1):.0f}% of the move (part top {z * 1000:.0f} mm)')

    def self_problem(self, qs, arm, state, margin=.03):
        """Does the arm fold onto itself on the joint path qs: hand end (wrist 2, wrist 3, gripper, fingers, camera) against
        upper arm, shoulder or forearm, forearm or wrist 1 against the shoulder end? 12/22: the grip check folded arm B's
        gripper onto its own forearm and nothing looked. A pair already that close at the start may stay, not touch."""
        R, c, h, n = self.boxes_along(qs, arm, state)
        def kind(name):
            for k, w in enumerate(('shoulder_link', 'upper_arm', 'forearm', 'wrist_1')):
                if w in name:
                    return k
            return 4
        k = [kind(x) for x in n]
        pairs = [(i, j) for i in range(len(n)) for j in range(len(n)) if (k[i], k[j]) in
                 ((0, 2), (0, 3), (1, 3), (0, 4), (1, 4), (2, 4))]
        def touch(i, j, m):
            return self._touch(R[:, i], c[:, i], np.broadcast_to(h[i] + m / 2, c[:, i].shape),
                               R[:, j], c[:, j], np.broadcast_to(h[j] + m / 2, c[:, j].shape))
        # wrist 2 sits 20-35 mm from the forearm in every pose, home too
        near = {(i, j): touch(i, j, min(margin, .01) if k[i] == 2 and 'wrist_2' in n[j] else margin) for i, j in pairs}
        folded = any(x[0] for x in near.values())  # it starts folded: it may unfold, without touching
        first = None
        for i, j in pairs:
            hit = near[i, j]
            if folded and hit.any():
                hit = touch(i, j, 0.)
                if hit[0]:
                    hit = np.zeros(len(hit), bool)
            if hit.any() and (first is None or np.argmax(hit) < first[0]):
                first = (int(np.argmax(hit)), n[i], n[j])
        if first is None:
            return None
        return (f'{arm} would fold onto itself at {100 * first[0] / max(len(R) - 1, 1):.0f}% of the move '
                f'({first[2].replace(PREFIX, "")} / {first[1].replace(PREFIX, "")})')

    def path_problem(self, qs, arm, state, every=4, margin=None):
        """First joint sample of `arm` (path qs, (N,6)) that comes near the other arm or the arm's own links, as text;
        None if clear."""
        idx = list(range(0, len(qs), every)) + [len(qs) - 1]
        own = self.self_problem(np.asarray(qs, float)[idx], arm, state)
        if own:
            return own
        other = 'arm_b' if arm == 'arm_a' else 'arm_a'
        paths = {arm: np.asarray(qs, float)[idx], other: [[float(state[f'{PREFIX}{other}_joint{i}']) for i in range(6)]]}
        hit = self.first_gap(paths['arm_a'], paths['arm_b'], state, margin)
        if hit is None:
            return None
        return (f'{arm} would come within {(self.margin if margin is None else margin) * 100:.0f} cm of the '
                f'other arm at {100 * idx[hit[0]] / max(len(qs) - 1, 1):.0f}% of the move ({hit[1]} / {hit[2]})')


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

from control.follow_controller import drain, late, quiet_gc, servo_step  # noqa: E402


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
                    raise RuntimeError(late(dt, t))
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
