"""Taking the cover out of a hand (part of tasks.handover): follow, line up, go in - or you put it into the gripper.

The follow stage used to stop for good. Why, and what happens now:
  - 'needs a 50 deg joint turn': any grasp more than 34 deg of wrist turn away was refused, and then arm B only
    watched. Now it CIRCLES the plate in small steps (align_step) until it is square to it: at the spot under arm B's
    camera 50 / 41 / 16 % of the ways to hold the plate (flat / 20 / 40 deg) were accepted before, all of them now.
  - 'plate tilted 60 deg': no tilt limit any more, only what the arm can reach.
  - 'wrist over the overhead limit': it waits closer to the plate instead of refusing.
  - it can still not be reached, is not seen, or takes longer than --give-after: arm B goes back to where it started
    and YOU put the plate between its fingers (give). Nothing ends the run, and Enter is the only key.
Your fingers: it only goes in while nothing is where the gripper's two fingers go down beside the plate ('lanes' from
perception.plate_tracker), however you hold it.
"""
import time

import numpy as np
from scipy.spatial.transform import Rotation

from perception import jaw_centre, plate_geometry as pg

LANE_POINTS = 12  # camera points in the jaw's way that are still noise (a finger there gives 80 and more)


def say(text):
    print(text, flush=True)


def paced(q, p, fast, slow=None, first=0., last=0., vmax=.45, acc=.3):
    """A planned straight move (joint samples q (N,6) and their TCP positions p (N,3)) replayed at `fast` (m/s) and at
    `slow` over its `first` and `last` metres, with a soft start and stop and no joint faster than vmax (rad/s).
    Returns (curve(t), seconds). (The planner's own timing crawls on straight moves: 10 cm took 4.4 s.)"""
    q, p = np.asarray(q, float), np.asarray(p, float)
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    ds, left = np.diff(s), s[-1] - s
    v = np.full(len(s), float(fast))
    if first > 0:
        v = np.minimum(v, np.interp(s, [first, first + .02], [slow, fast]))
    if last > 0:
        v = np.minimum(v, np.interp(left, [last, last + .02], [slow, fast]))
    v = np.minimum(v, np.sqrt(.004 ** 2 + 2 * acc * np.minimum(s, left)))
    rate = np.max(np.abs(np.diff(q, axis=0)), axis=1) / np.maximum(ds, 1e-7)  # rad per m
    v = np.minimum(v, vmax / np.maximum(np.maximum(np.r_[rate[0], rate], np.r_[rate, rate[-1]]), 1e-6))
    t = np.r_[0., np.cumsum(ds / (.5 * (v[1:] + v[:-1])))]
    return (lambda x: np.array([np.interp(min(max(x, 0.), t[-1]), t, q[:, j]) for j in range(6)])), float(t[-1])


def held_end(T, side):
    """World direction from the plate's centre to the end the hand holds (None if unknown)."""
    return T[:3, 0] * (1. if side == '+x' else -1.) if side in ('+x', '-x') else None


class HandTake:
    """Mixin for tasks.handover.Handover (kinematics, boxes, controller and tracker link come from there)."""

    # ------------------------------------------------------------------ where to
    def waiting_poses(self, T, side, q):
        """TCP poses in front of the plate, square to its face, jaw across it: one per way round of the jaw, the one
        that turns the wrist less first. --standoff away, or closer if the wrist would be over the overhead limit. Ways
        in that did not work from here (no_way) are left out until the plate is held differently.
        Returns [dict(F TCP pose, G grasp pose, at grasp point on the face, gx, lane, gap)] or a reason (str)."""
        a = self.a
        self.no_way = [(P, x) for P, x in self.no_way if np.linalg.norm(P[:3, 3] - T[:3, 3]) < .03
                       and pg.rot_angle(P[:3, :3].T @ T[:3, :3]) < np.radians(15)]
        if T[2, 3] < a.table_z + a.min_grasp_h:
            return f'hold it higher: {(T[2, 3] - a.table_z) * 100:.0f} cm above the table, at least {a.min_grasp_h * 100:.0f}'
        gx = {'+x': -a.grasp_offset, '-x': a.grasp_offset}.get(side, 0.)
        lane = {'+x': 0, '-x': 2}.get(side, 1)
        R = self.tcp_world(q)[:3, :3]
        lo, hi = self.box[[0, 2, 4]], self.box[[1, 3, 5]]
        out, why = [], ''
        for roll in (1, -1):
            G, width = pg.grasp_at(T, gx, R, self.poly, a.insertion, roll)
            G[:3, 3] -= G[:3, 0] * self.jaw_off
            if any(G[:3, 0] @ x > 0 for _, x in self.no_way):
                why = why or 'the arm cannot go straight in there: hold the plate lower or turn it a bit'
                continue
            for gap in sorted({a.standoff, min(.15, a.standoff), min(.12, a.standoff), .10}, reverse=True):
                F = G.copy()
                F[:3, 3] += T[:3, 2] * (a.insertion + gap)
                over = self.wrist_top(F) - (a.max_wrist_z - .005)
                if over > 0:
                    why = why or f'too high for the overhead beam: lower the plate {over * 100 + 1:.0f} cm'
                elif np.any(F[:3, 3] < lo) or np.any(F[:3, 3] > hi):
                    d = np.clip(F[:3, 3], lo, hi) - F[:3, 3]
                    why = (f'outside the work area: move it x {d[0] * 100:+.0f} y {d[1] * 100:+.0f} z {d[2] * 100:+.0f} cm '
                           '(under arm B\'s camera is best)')
                else:
                    out.append({'F': F, 'G': G, 'at': T[:3, 3] + T[:3, 0] * gx, 'gx': gx, 'lane': lane, 'gap': gap})
                    break
        return out or why

    def align_step(self, goal, q, deg):
        """One step (at most `deg` of turn, 4 mm per deg) of the arc around the plate to goal['F'].
        Returns (joint goal, True if that is F, '') or (None, False, why). One IK per call: it runs in the 5 ms loop."""
        a = self.a
        T0 = self.tcp_world(q)
        M, last = pg.arc_step(T0, goal['F'], goal['at'], np.radians(deg), .004 * deg)
        over = self.wrist_top(M) - (a.max_wrist_z - .003)
        if over > 0:  # the arc bulges over the overhead limit: pass lower
            M[2, 3] -= over
            last = False
        r0, r1 = np.linalg.norm(T0[:3, 3] - goal['at']), np.linalg.norm(M[:3, 3] - goal['at'])
        if r1 < .085 and r1 < r0 - .001:
            return None, False, 'no room between the plate and the overhead beam: lower the plate'
        try:
            qn = self.quick.ik(self.T_bw @ M, q)
        except ValueError:
            return None, False, 'arm B cannot reach it there: ' + self.better(goal)
        turn = np.max(np.abs(qn - q))
        if turn > a.max_jump:
            return None, False, f'the wrist would have to flip ({np.degrees(turn):.0f} deg): ' + self.better(goal)
        st = self.state(moving=True)
        st.update({f'{self.prefix}arm_b_joint{i}': float(v) for i, v in enumerate(qn)})
        own = self.boxes.self_problem([q, qn], 'arm_b', st)
        if own:
            return None, False, own
        if not self.boxes.clear(st):
            return None, False, f'arm B would come within {a.arm_gap * 100:.0f} cm of arm A'
        return qn, last, ''

    def better(self, goal):
        """How to hold the plate so that arm B can take it: flat, 30 cm in front of its camera at the start pose."""
        T_c = self.tcp_world(self.qb_start) @ np.linalg.inv(self.T_c_tcp)
        d = (T_c[:3, 3] + .3 * T_c[:3, 2] - goal['at']) * 100
        return f'hold it flatter and move it x {d[0]:+.0f} y {d[1]:+.0f} z {d[2]:+.0f} cm'

    # ------------------------------------------------------------------ look for it
    def aim_q(self, c, q):
        """Joints that turn arm B's camera to the point c (world) from where the camera is now: the hand end turns, the
        camera stays where it is. None if it cannot."""
        T = self.tcp_world(q) @ np.linalg.inv(self.T_c_tcp)
        z = c - T[:3, 3]
        z /= np.linalg.norm(z)
        axis = np.cross(T[:3, 2], z)
        ang = np.arctan2(np.linalg.norm(axis), T[:3, 2] @ z)
        if ang > 1e-4:
            T[:3, :3] = Rotation.from_rotvec(axis / np.linalg.norm(axis) * ang).as_matrix() @ T[:3, :3]
        G = T @ self.T_c_tcp
        G[2, 3] -= max(0., self.wrist_top(G) - self.a.max_wrist_z + .005)
        try:
            qn = self.ik_world(G, q)
        except ValueError:
            return None
        return qn if np.max(np.abs(qn - q)) < 1.3 else None

    def look_around(self, seconds):
        """The plate is not in view: turn arm B's camera from spot to spot, 28 cm above the table, until SAM3 sees it."""
        a, link = self.a, self.link
        seen = lambda: link.plate() is not None or link.sight() is not None
        end, z = time.monotonic() + seconds, a.table_z + .28
        q0 = self.here()[0]
        spots = []
        for x, y in ((.80, .40), (.95, .20), (.95, .55), (.80, .65), (.60, .55), (.55, .25), (.75, .15)):
            if self.seat_xy is not None and np.hypot(x - self.seat_xy[0], y - self.seat_xy[1]) < a.zone_r + .10:
                continue
            q = self.aim_q(np.array([x, y, z]), q0)
            if q is not None:
                spots.append((x, y, q))
        say(f'\n=== Arm B turns its camera to look for the plate ({len(spots)} directions, Enter = stop looking).')
        while spots and time.monotonic() < end:
            for x, y, q in list(spots):
                try:
                    self.move_traj(self.planner.plan_joint_trajectory(self.here()[0], q), scale=.6)
                except RuntimeError as e:
                    if 'stopped' in str(e):
                        raise
                    say(f'  not to x {x * 1000:.0f} y {y * 1000:.0f} mm: {e}')
                    spots = [s for s in spots if s[2] is not q]
                    link.spin(.3)
                    continue
                say(f'  looking at x {x * 1000:.0f} y {y * 1000:.0f} mm...')
                t = time.monotonic() + 2.2  # SAM3 looks about once a second
                while time.monotonic() < t:
                    link.spin(.05)
                    if seen():
                        c = link.sight()
                        say('  found the plate' + ('' if c is None else f' at x {c[0] * 1000:.0f} y {c[1] * 1000:.0f} z '
                                                   f'{c[2] * 1000:.0f} mm') + '.')
                        return True
                if self.entered() or time.monotonic() > end:
                    return False
        return False

    # ------------------------------------------------------------------ follow and line up
    def follow(self):
        """Keep the plate in view, circle it until the gripper is square to it, and stand still once it is still.
        Returns ('ready', joints), or 'give' (took too long / cannot be reached), 'lost', 'abort' (Enter)."""
        a, link = self.a, self.link
        st = {'stamp': None, 'q': None, 'c': None, 'R': None, 'lock': None, 'goals': [], 'k': 0, 'deg': 20., 'there': False,
              'fails': 0, 'why': '', 'watched': None, 'stuck': None}
        self.goal = None

        def same_place(d):
            """Is the plate still where arm B lines up / waits for it?"""
            T0, end0 = st['lock']
            if d.get('source') == 'coarse':  # centre only (outline not matched in this frame)
                return np.linalg.norm(d['T'][:3, 3] - T0[:3, 3]) < 1.5 * a.lock_mm / 1000
            end = held_end(d['T_avg'], d['hand'])
            if end is not None and (end0 is None or end @ end0 < 0):
                return False
            dist, ang = pg.pose_delta(d['T_avg'], T0)
            return dist < a.lock_mm / 1000 and np.degrees(ang) < a.lock_deg

        def watch(q, why):
            """Orientation unknown, or no pose in front of it is allowed: keep the camera on it."""
            st.update(why=why, there=False, goals=[])
            if st['watched'] is not None and np.linalg.norm(st['c'] - st['watched']) < .005:
                return st['q']  # still aimed at it: do not move for noise
            w = self.watch_q(st['c'], q)
            if w[0] is not None:
                st['q'], st['watched'] = w[0], None if w[1] == 'part' else st['c'].copy()
            elif w[1]:
                st['why'] = why + '; ' + w[1]
            return st['q']

        def goal_fn(q, t):
            d = link.plate(coarse=True)
            c = link.sight() if d is None else None
            if c is not None:  # SAM3 sees it, the outline does not fit yet: keep the camera on it, 30 cm away
                on_the_way = st['watched'] is None and st['q'] is not None and np.max(np.abs(st['q'] - q)) < .05
                if st['c'] is None or np.linalg.norm(c - st['c']) > .005 or on_the_way:
                    st.update(c=c, R=None, lock=None, there=False)
                    watch(q, 'SAM3 sees it, its outline does not fit yet: top face to the camera, fingers only on one narrow end')
                return st['q']
            if d is None:  # tracker gap: keep the last goal for a moment, then stop where it is
                return st['q'] if time.monotonic() - link.seen_t < a.hold_s else None
            if d['stamp'] == st['stamp']:
                return st['q']
            st['stamp'] = d['stamp']
            coarse = d.get('source') == 'coarse'
            if coarse:  # only a blob's centre: never run after it
                st.update(why='turn the top face to the camera', there=False)
                return st['q']
            if st['lock'] is not None and not same_place(d):
                st.update(lock=None, there=False)
            if st['lock'] is None and d.get('cam_dist_m', 0.) > a.come_closer and not st.get('no_closer'):
                # from 50 cm the outline is off by up to 90 deg (real pictures, 12/22): first come to it, then line up
                c = d['T'][:3, 3]
                if st['c'] is None or np.linalg.norm(c - st['c']) > .01 or \
                        st['q'] is None or (st['watched'] is None and np.max(np.abs(st['q'] - q)) < .05):
                    st.update(c=c.copy(), R=None)
                    before = st['q']
                    watch(q, 'coming closer')
                    st['no_closer'] = st['q'] is before and st['watched'] is None  # it cannot: line up from here
                return st['q']
            if st['lock'] is None:
                c = d['T'][:3, 3]
                if st['c'] is None or st['R'] is None or np.linalg.norm(c - st['c']) > .15:  # first sight, or a jump: take it as it is
                    st['c'], st['R'] = c.copy(), d['T'][:3, :3]
                else:
                    st['c'] = st['c'] + a.watch_smooth * (c - st['c'])
                    R = pg.turned(d['T'], pg.make_T(st['R'], c))[:3, :3]
                    if pg.rot_angle(st['R'].T @ R) < np.radians(25):
                        R = Rotation.from_matrix([st['R'], R]).mean([1 - a.watch_smooth, a.watch_smooth]).as_matrix()
                    st['R'] = pg.turned(pg.make_T(R, c), d['T'])[:3, :3]  # the tracker's own way round
                steady = d['still_s'] >= a.lock_after
                T = d['T_avg'] if steady else pg.make_T(st['R'], st['c'])
                goals = self.waiting_poses(T, d['hand'], q)
                if isinstance(goals, str):
                    return watch(q, goals)
                st.update(goals=goals, k=0, watched=None)
                if steady:
                    st.update(lock=(T, held_end(T, d['hand'])), fails=0, deg=20.)
            if st['there'] and st['lock'] is not None:
                return st['q']  # square to it, and it has not moved: stand still
            if not st['goals']:
                return st['q']
            qn, last, why = self.align_step(st['goals'][st['k']], q, st['deg'])
            if qn is not None:
                st.update(q=qn, there=last, why='', fails=0, deg=min(20., st['deg'] * 1.5), stuck=None)
                self.goal = st['goals'][st['k']]
            else:
                st.update(fails=st['fails'] + 1, deg=max(4., st['deg'] / 2), q=q.copy(), there=False)
                if st['fails'] >= 4:
                    if st['lock'] is not None and st['k'] + 1 < len(st['goals']):
                        st.update(k=st['k'] + 1, fails=0, deg=20.)  # the jaw the other way round
                    else:
                        st['why'] = why
                        st['stuck'] = st['stuck'] or time.monotonic()
            return st['q']

        def done_fn(q, v, goal, t):
            d = link.plate(coarse=True)
            if time.monotonic() > self.give_at:
                return 'give'
            if d is None:
                self.status(None, 'follow')
                if link.sight() is not None:
                    link.seen_t = time.monotonic()
                return 'lost' if time.monotonic() - link.seen_t > a.lost_s else None
            self.why = st['why']
            if st['stuck'] is not None and time.monotonic() - st['stuck'] > (.5 if self.a_blocks() else a.stuck_s):
                return 'give'
            lined_up = (st['there'] and st['lock'] is not None and st['q'] is not None
                        and np.max(np.abs(st['q'] - q)) < .01 and np.max(np.abs(v)) < .02)
            track = d.get('source') != 'coarse'
            lane = d.get('lanes', [0, 0, 0])[self.goal['lane']] if self.goal is not None else 0
            missing = []
            if not track or d['fit'] < a.grasp_fit:
                missing.append('turn the top face to the camera')
            if st['why']:
                missing.append(st['why'])
            elif not lined_up:
                missing.append('lining up')
            if d['still_s'] < a.still_s:
                missing.append(f'still {d["still_s"]:.1f} of {a.still_s:.1f} s')
            if lane > LANE_POINTS:
                missing.append('your hand is in the way of the gripper: hold the plate by one narrow END')
            self.status(d, 'follow', ' | ' + ('; '.join(missing) if missing else 'READY'))
            return 'ready' if not missing and d['stamp'] == st['stamp'] else None

        self.here()
        return self.c.servo(goal_fn, done_fn, vmax=a.follow_vmax, amax=a.follow_amax, vlin=a.follow_mps,
                            fk=self.model.fk, max_time=a.follow_time, lower=self.model.lower, upper=self.model.upper)

    def a_blocks(self):
        """Is arm A (above the engine for the seat picture) what keeps arm B from lining up?"""
        return 'arm A' in self.why and self.a_away()

    # ------------------------------------------------------------------ go in
    def go_in(self):
        """From in front of the plate straight onto it in one move: --approach-mps, --insert-mps for the last 3 cm
        before the face. Until the fingertips reach the face the line moves with the plate (at most --slide-in-m).
        The grab does not have to be exact: arm A's camera measures afterwards how the plate sits in the gripper. The
        plate only has to be between the fingers when they pass its face (~5 mm on each side).
        Returns ('in', TCP pose, plate dict) or (reason, None, None)."""
        a, link = self.a, self.link
        q0, _ = self.here()
        d = link.plate()
        if d is None or self.goal is None:
            return 'lost', None, None
        T_p = d['T_avg']
        T0 = self.tcp_world(q0)
        G, width = pg.grasp_at(T_p, self.goal['gx'], T0[:3, :3], self.poly, a.insertion)
        G[:3, 3] -= G[:3, 0] * self.jaw_off  # the middle of the jaw, not the TCP, over the middle of the plate
        side = (T0[:3, 3] - G[:3, 3]) - T_p[:3, 2] * ((T0[:3, 3] - G[:3, 3]) @ T_p[:3, 2])
        if width > a.max_opening:
            return f'plate {width * 1000:.0f} mm wide at the grasp: too wide for the jaw', None, None
        if np.linalg.norm(side) > .03 or pg.rot_angle(T0[:3, :3].T @ G[:3, :3]) > np.radians(15):
            return 'the plate moved', None, None
        problem = None
        for turn in (0, 4, -4):  # deg about the plate's normal: a line the arm cannot do exactly often works a bit turned
            Gt = G.copy()
            Gt[:3, :3] = Rotation.from_rotvec(np.radians(turn) * T_p[:3, 2]).as_matrix() @ G[:3, :3]
            try:
                traj = self.planner.plan_cartesian_trajectory(q0, self.T_bw @ Gt, stage=0)
            except ValueError as e:
                problem = problem or f'no way in from here ({e})'
                continue
            pr = self.b_path_problem(traj.q)
            if not pr:
                G = Gt
                break
            problem = problem or pr
        else:
            self.no_way.append((T_p, G[:3, 0].copy()))  # the next try is with the jaw the other way round
            return problem, None, None
        curve, dur = paced(traj.q, traj.tcp[:, :3, 3], a.approach_mps, a.insert_mps, last=pg.TIP_PAST_TCP + a.insertion + .03,
                           vmax=.8 * a.approach_vmax)
        say(f'Going in: {np.linalg.norm(T0[:3, 3] - G[:3, 3]) * 100:.0f} cm in {dur:.1f} s. Keep holding it (Enter stops).')
        st = {'dq': np.zeros(6), 'slide': np.zeros(3), 'stamp': d['stamp'], 'seen': d['stamp'], 'hand': 0}

        def tip_gap(q, plate_dz=0.):
            """Fingertips in front of the plate's face (m); < 0: already beside it."""
            return (self.tcp_world(q)[:3, 3] - T_p[:3, 3]) @ T_p[:3, 2] - pg.TIP_PAST_TCP - plate_dz

        def goal_fn(q, t):
            d2 = link.plate(max_age=1.0)
            if d2 is not None and d2['stamp'] != st['stamp']:
                st['stamp'] = d2['stamp']
                now = link.recent_pose()
                if now is not None and tip_gap(q) > .005:
                    dp, _ = pg.drift(T_p, now)
                    slide = np.clip(dp, -a.slide_in_m, a.slide_in_m)
                    if np.linalg.norm(slide - st['slide']) > .0015:
                        J = self.model.jacobian(q)
                        move = self.T_bw[:3, :3] @ T_p[:3, :3] @ slide  # arm_b_base
                        st['dq'] = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), np.r_[move, 0., 0., 0.])
                        st['slide'] = slide
            return curve(t) + st['dq']

        def done_fn(q, v, goal, t):
            d2, now = link.plate(max_age=1.0), link.recent_pose()
            if d2 is not None and now is not None and d2['stamp'] != d['stamp']:
                # arm B's camera may lose it close up; while it sees it, watch it (median of 3 frames)
                dp, ang = pg.drift(T_p, now)
                off = dp - st['slide']
                gap = tip_gap(q, dp[2])
                # tight only while the fingertips pass the face (they could land on it). Once they are 1 cm past it the
                # plate cannot leave the fingers any more and the gripper hides half of it: just close
                room = a.abort_jaw_m if -.003 <= gap <= .005 else a.abort_insert_m
                if gap > -.010 and (abs(off[1]) > room or abs(off[0]) > a.abort_insert_m or abs(off[2]) > a.max_dz
                                    or ang > a.abort_deg):
                    return (f'the plate moved ({off[0] * 1000:+.0f} mm along, {off[1] * 1000:+.0f} across, '
                            f'{off[2] * 1000:+.0f} in depth, {ang:.0f} deg)')
                if d2['stamp'] != st['seen']:  # a hand beside the plate, twice in a row, while there is time to stop
                    st['seen'] = d2['stamp']
                    st['hand'] = st['hand'] + 1 if d2.get('lanes', [0, 0, 0])[self.goal['lane']] > 3 * LANE_POINTS else 0
                if gap > .02 and st['hand'] >= 2:
                    return 'a hand came in the way of the gripper'
            if t >= dur and np.max(np.abs(curve(dur) + st['dq'] - q)) < .003 and np.max(np.abs(v)) < .006:
                return 'in'
            return None

        res, q = self.c.servo(goal_fn, done_fn, vmax=a.approach_vmax, amax=a.follow_amax, kp=6., fk=self.model.fk,
                              max_time=dur + 6., lower=self.model.lower, upper=self.model.upper)
        if res != 'in':
            gap = tip_gap(q)
            if res != 'abort' and gap < .03:  # fingers beside or right at the plate: straight out before anything else
                self.back_out(.03 - gap + .01)
            return res, None, None
        T = T_p.copy()
        T[:3, 3] += T_p[:3, :3] @ st['slide'] - G[:3, 0] * self.jaw_off
        return 'in', self.tcp_world(q), {**d, 'T': T}

    # ------------------------------------------------------------------ the middle of the jaw (perception.jaw_centre)
    def learn_jaw_centre(self):
        """The closed jaw holds the plate in its middle: where arm B's camera sees it now is where it sees the middle of the
        jaw, and the next grabs are shifted by that. The pictures came in while you let go: no extra waiting."""
        self.wrist_grip = None
        try:
            for k in range(3):
                views = self.jaw_views()
                fits = self.fit_in_jaw(views)
                if self.wrist_grip is not None or k == 2:
                    break
                self.watch_jaw()  # your hand may have been in the last pictures: look again
                self.link.spin(1.5)
            if self.wrist_grip is None and len(views):
                np.savez_compressed('handover_runs/jaw_not_seen.npz', *[np.asarray(P, np.float32) for P in views])
            if self.a.jaw_offset_mm is not None:
                return
            x = [jaw_centre.beside(T) for T in fits]
            if len(x) < 2 or np.ptp(x) > .003 or abs(np.median(x)) > .012:
                say(f'  (middle of the jaw not measured: the plate in the gripper was seen in {len(x)} of {len(views)} pictures)')
                if not jaw_centre.PATH.exists():
                    jaw_centre.add()  # practice does not ask for it again
                return
            x, before = float(np.median(x)), self.jaw_off
            # it missed with the old value and the new one is different: the old one was wrong, do not average with it
            self.jaw_off, self.jaw_n = jaw_centre.add(x * 1000, forget=self.missed and abs(x - before) > .0025)
            self.missed = False
            say(f'  middle of the jaw: arm B\'s camera sees the plate {x * 1000:+.1f} mm beside it. The next grabs are shifted '
                f'by {self.jaw_off * 1000:+.1f} mm (this one {before * 1000:+.1f})')
        except Exception as e:  # only a help for the next grab: never a reason to end this run
            say(f'  (middle of the jaw not measured: {type(e).__name__} {e})')

    def fit_in_jaw(self, views):
        """The D outline in each picture of the plate in the closed jaw, round end both ways. Keeps self.wrist_grip (as
        measure_grip returns it) if the pictures agree: that alone is enough to place it. Returns the poses (tool0)."""
        z, ways = self.T_tool0_tcp[2, 3], {}
        heights = [pg.face_height(P, z) for P in views]  # a plate pushed far in is > 10 mm from where the fit used to start
        full = [x for x in (pg.face_filled(P, z) for P in views) if x is not None]
        self.hollow = len(full) >= 2 and float(np.median(full)) < .4
        for e in (1., -1.):
            R = np.array([[0., e, 0.], [e, 0., 0.], [0., 0., -1.]])
            got = [pg.in_jaw(P, z, self.poly, self.outline, [pg.make_T(R, np.array([0., y, z + (.003 if f is None else f)]))
                                                             for y in (-.02, 0., .02)]) for P, f in zip(views, heights)]
            ways[e] = [g for g in got if g[0] is not None and g[0][1, 0] * e > 0]
        points = {e: sum(n for _, n in g) for e, g in ways.items()}
        e = max(points, key=points.get)
        fits = [T for T, _ in ways[e]]
        if len(fits) < 2:
            say(f'  arm B\'s camera: outline not found in {len(views)} pictures (face at '
                f'{", ".join("?" if f is None else f"{f * 1000:+.0f}" for f in heights)} mm from the TCP)')
            return fits
        margin = 1. - points[-e] / points[e]  # how much worse the D fits the other way round
        C = np.array([T[:3, 3] for T in fits])
        good = np.linalg.norm(C - np.median(C, axis=0), axis=1) < .006  # 1 real picture in 30 was 17 mm off
        if good.sum() >= max(2, .6 * len(fits)):
            fits = [T for T, g in zip(fits, good) if g]
            C = C[good]
        k = int(np.argmin(np.linalg.norm(C - np.median(C, axis=0), axis=1)))
        T = pg.make_T(Rotation.from_matrix(np.array([X[:3, :3] for X in fits])).mean().as_matrix(), np.median(C, axis=0))
        spread = float(np.max(np.linalg.norm(C - C[k], axis=1)))
        say(f'  plate in the gripper, seen by arm B: {T[1, 3] * 1000:+.1f} mm along it, face '
            f'{(T[2, 3] - z) * 1000:+.1f} mm from the TCP, {len(fits)} pictures within {spread * 1000:.1f} mm, round end margin {margin:.2f}')
        if self.expected is not None and abs(T[1, 3] - self.expected[1, 3]) > .010:
            say(f'  ... but the tracker had it {self.expected[1, 3] * 1000:+.1f} mm along the gripper: one of them is wrong, '
                'measuring again')
            return fits
        if spread < .006 and margin >= .2:
            T[0, 3] -= jaw_centre.beside(T)  # the closed jaw holds it in its middle, whatever the camera says
            a_t, c_t, dz, tilt = pg.tool_plate(T, self.T_tool0_tcp)
            self.wrist_grip = {'T': T, 'a': a_t, 'c': c_t, 'dz': dz, 'tilt': tilt, 'margin': margin,
                               'info': f"arm B's camera, {len(fits)} pictures within {spread * 1000:.1f} mm, "
                                       f'round end margin {margin:.2f}'}
        return fits

    # ------------------------------------------------------------------ the sure way
    def b_start_pose(self):
        """Arm B back to where it stood at the start of the run, if it is away from there. Raises if not clear."""
        q, _ = self.here()
        if np.max(np.abs(q - self.qb_start)) < .02:
            return
        traj = self.planner.plan_joint_trajectory(q, self.qb_start)
        say(f'Arm B goes back to its start pose ({traj.time[-1]:.1f} s).')
        self.move_traj(traj)

    @staticmethod
    def height_advice(P, z):
        """Is the plate at the right height between the open fingers? P: wrist camera points (tool0), z: of the TCP.
        Returns (good?, what to do)."""
        f = pg.face_height(P, z)
        if f is None:
            return False, 'no plate between the fingers yet'
        off = (f - (pg.TIP_PAST_TCP - pg.THICKNESS)) * 1000  # 0: underside level with the fingertips; > 0: too low
        if off > 5:
            return False, f'{off:.0f} mm too LOW: push it up'
        if off < -7:
            return False, f'{-off:.0f} mm too HIGH: lower it a little'
        return True, 'height is GOOD: hold it there, Enter = close'

    def coach(self, ask):
        """ask() (Enter), and while it waits arm B's camera says whether the plate is too high or too low."""
        last = {'word': None, 'look': 0., 'said': 0.}

        def look(m):
            now = time.monotonic()
            if now - last['look'] < .5:
                return
            last['look'] = now
            try:
                text = self.height_advice(self.jaw_points(m), self.T_tool0_tcp[2, 3])[1]
            except Exception as e:  # only a help
                text = f'no help with the height: {type(e).__name__} {e}'
            word = text.split(' mm ')[-1]
            if word != last['word'] or (' mm ' in text and now - last['said'] > 3.):
                say('  ' + text)
                last.update(word=word, said=now)
        sub = self.jaw_camera(look)
        try:
            ask()
        finally:
            self.link.node.destroy_subscription(sub)

    def give(self, why, ask):
        """You put the plate between arm B's open fingers; Enter closes them. ask(): waits for Enter."""
        say(f'\n=== {why}. The sure way: put it into the gripper yourself.')
        try:
            self.b_start_pose()
        except RuntimeError as e:
            say(f'  arm B stays where it is ({e}).')
        say('Hold the plate by one narrow END, TOP face towards the gripper, and push it up between the two fingers until '
            'its underside is level with the fingertips (the long sides go to the fingers).\n'
            'Your fingers away from the jaw. Enter = close.')
        self.coach(ask)
        self.here()
