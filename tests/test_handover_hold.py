"""Offline run of tasks.handover's follow -> approach -> insert with a hand that is never quite still, and of the
"grab it roughly, measure it with arm A, correct the place" chain. No ROS, no robot: ROS and PyKDL are stubbed, arm B
is a kinematic model of cell_robotiq.urdf, time is simulated. The noise levels are assumptions, not measurements.
  python3 -m pytest -q tests/test_handover_hold.py      (or: python3 tests/test_handover_hold.py)"""
import collections
import contextlib
import json
import os
import sys
import tempfile
import types
import unittest
import xml.etree.ElementTree as ET
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
os.chdir(ROOT)
sys.path[:0] = [ROOT, os.path.join(ROOT, 'calibration')]
from perception import plate_geometry as pg  # noqa: E402

STUBS = ('rclpy rclpy.duration rclpy.parameter rclpy.node rclpy.qos rclpy.signals rclpy.time geometry_msgs geometry_msgs.msg '
         'sensor_msgs sensor_msgs.msg std_msgs std_msgs.msg visualization_msgs visualization_msgs.msg tf2_ros PyKDL '
         'tf2_msgs tf2_msgs.msg builtin_interfaces builtin_interfaces.msg cv2').split()


def load():
    """tasks.handover, the place planner and the follower with ROS stubbed only while they are imported."""
    missing = {}
    for name in STUBS:
        try:
            __import__(name)
        except ImportError:
            m = types.ModuleType(name)
            m.__path__ = []
            m.__getattr__ = lambda n: type(n, (), {'__init__': lambda self, *a, **k: None})
            missing[name] = m
    # (on the Jetson nothing is missing: import normally, and leave the real ROS modules loaded)
    with patch.dict(sys.modules, missing) if missing else contextlib.nullcontext():
        import place_planner
        from control import follow_controller
        from motion_planning import trajectory_planner
        from tasks import full_grasp, handover
    return handover, follow_controller, trajectory_planner, place_planner, full_grasp


H, FC, TP, PP, FULL_GRASP = load()
_, POLY, _ = pg.plate_model(3.0)


class Arm:
    """arm_b_tcp kinematics from the URDF (numpy; same interface as motion_planning.RobotKinematics)."""

    def __init__(self, urdf='urdf/cell_robotiq.urdf'):
        J = {j.find('child').get('link'): j for j in ET.parse(urdf).getroot().findall('joint')}

        def origin(j):
            o, T = j.find('origin'), np.eye(4)
            if o is not None:
                T[:3, 3] = [float(v) for v in o.get('xyz', '0 0 0').split()]
                T[:3, :3] = Rotation.from_euler('xyz', [float(v) for v in o.get('rpy', '0 0 0').split()]).as_matrix()
            return T
        link, chain = 'arm_b_tcp', []
        while link in J:
            j = J[link]
            chain.append((origin(j), None if j.get('type') == 'fixed' else
                          np.array([float(v) for v in j.find('axis').get('xyz').split()])))
            link = j.find('parent').get('link')
        self.seg, A = [], np.eye(4)
        for T, ax in chain[::-1]:
            A = A @ T
            if ax is not None:
                K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                self.seg.append((A, ax, K, K @ K))
                A = np.eye(4)
        self.tail = A
        self.lower, self.upper = np.full(6, -6.2), np.full(6, 6.2)

    def run(self, q, jac=False):
        T, ax = np.eye(4), []
        for qi, (A, a, K, K2) in zip(q, self.seg):
            T = T @ A
            if jac:
                ax.append((T[:3, 3].copy(), T[:3, :3] @ a))
            R = np.eye(4)
            R[:3, :3] += np.sin(qi) * K + (1 - np.cos(qi)) * K2
            T = T @ R
        T = T @ self.tail
        return (T, np.array([np.r_[np.cross(w, T[:3, 3] - p), w] for p, w in ax]).T) if jac else T

    def fk(self, q):
        return self.run(q)

    def jacobian(self, q):
        return self.run(q, True)[1]

    def solve(self, G, seed):
        q = np.array(seed, float)
        for _ in range(60):
            T, J = self.run(q, True)
            e = np.r_[G[:3, 3] - T[:3, 3], Rotation.from_matrix(G[:3, :3] @ T[:3, :3].T).as_rotvec()]
            if np.linalg.norm(e[:3]) < 1e-6 and np.linalg.norm(e[3:]) < 1e-6:
                return 0, q, (0., 0.)
            q = q + np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-8 * np.eye(6), e), -.3, .3)
        return -1, q, (1., 1.)


ARM = Arm()
PLATE = pg.make_T(Rotation.from_euler('zx', [30, 25], degrees=True).as_matrix(), np.array([1.0, .5, .48]))


def start_q():
    G, _ = pg.grasp_pose(PLATE, '+x', np.eye(3), POLY)
    G[:3, 3] += PLATE[:3, 2] * .22
    rng = np.random.default_rng(1)
    for _ in range(400):
        rc, q, _ = ARM.solve(G, rng.uniform(-2.2, 2.2, 6))
        q = (q + np.pi) % (2 * np.pi) - np.pi
        if rc == 0 and np.linalg.svd(ARM.jacobian(q))[1][-1] > .12:
            return q
    raise RuntimeError('no start pose')


Q0 = start_q()


class World:
    """Simulated time, a hand holding the plate, the plate tracker, and arm B."""

    def __init__(self, seed, sway=.002, noise=.001, noise_deg=1., moves=(), **opts):
        self.rng, self.t, self.q = np.random.default_rng(seed), 100., Q0.copy()
        self.sway, self.noise, self.noise_deg, self.moves = sway, noise, noise_deg, moves
        self.x, self.w, self.hist = np.zeros(3), np.zeros(3), collections.deque(maxlen=200)
        self.next_obs, self.true, self.stage, self.stage_t = self.t, PLATE, '', self.t
        self.passing = None  # how far off across the jaw the plate really is when the fingertips pass its face (m)
        defaults = Obj(standoff=.18, still_s=2., watch_dist=.30, watch_smooth=.5, hold_s=.8, follow_mps=.12,
                       follow_vmax=.35, follow_amax=.8, follow_time=40., lost_s=6., max_tilt=50., max_jump=.6,
                       min_grasp_h=.10, max_wrist_z=1.5, grasp_fit=.6, pre_gap=.06, approach_mps=.05, approach_vmax=.2,
                       insert_mps=.025, abort_move_m=.015, abort_deg=10., abort_insert_m=.015, slide_in_m=.010,
                       abort_jaw_m=.004, grasp_offset=.015, insertion=pg.GRASP_INSERTION, max_opening=.080, max_dz=.008,
                       lock_after=.5, lock_mm=10., lock_deg=8., retarget_mm=4., table_z=.082, follow_drop=.10,
                       hand_ik_retry=False, frame_margin=.03)
        defaults.__dict__.update(opts)
        self.a = defaults
        H.time = Obj(monotonic=lambda: self.t, time=lambda: self.t)
        link = H.Link.__new__(H.Link)
        link.msg, link.msg_t, link.seen_t, link.msg_a, link.msg_a_t = None, 0., 0., None, 0.
        link.track, link._recent = collections.deque(maxlen=10), (None, None)
        link.grip_pub = Mock()
        link.spin = self.spin
        self.link = link
        ho = H.Handover.__new__(H.Handover)
        ho.a, ho.link, ho.model, ho.poly = defaults, link, ARM, POLY
        ho.planner = TP.TrajectoryPlanner(ARM, .5, .8)
        ho.T_wb = ho.T_bw = np.eye(4)  # the kinematic chain starts at the world
        ho.box, ho.capped, ho.a_zone, ho.pending_a, ho.retry_ref = np.array([-5, 5] * 3, float), '', False, None, None
        ho.boxes = Mock(clear=Mock(return_value=True), path_problem=Mock(return_value=None),
                        ceiling_problem=Mock(return_value=None))
        ho.state, ho.here, ho.status = dict, lambda: (self.q.copy(), 1.), lambda *k: None
        ho.watch_q = lambda c, q: (None, 'not in this test')
        ho.c = Obj(servo=self.servo)
        self.ho = ho
        self.spin(.3)

    def spin(self, s):
        for _ in range(int(s / .005)):
            self.tick(.005)

    def tick(self, dt):
        self.t += dt
        if self.stage == 'insert':
            off = np.linalg.inv(self.true) @ ARM.fk(self.q)
            if off[2, 3] > pg.TIP_PAST_TCP:
                self.passing = abs(off[1, 3])
        if self.t < self.next_obs:
            return
        self.next_obs += .1
        k = np.exp(-.1 / .8)  # slow sway of the hand (std per axis = sway) ...
        self.x = k * self.x + np.sqrt(1 - k * k) * self.sway * self.rng.normal(size=3)
        self.w = k * self.w + np.sqrt(1 - k * k) * np.radians(self.sway * 300) * self.rng.normal(size=3)
        T = PLATE.copy()
        T[:3, 3] += self.x
        for stage, after, dp in self.moves:  # ... plus deliberate moves (plate axes) at a point of the run
            if stage == self.stage and self.t - self.stage_t > after:
                T[:3, 3] += PLATE[:3, :3] @ np.array(dp)
        T[:3, :3] = Rotation.from_rotvec(self.w).as_matrix() @ T[:3, :3]
        self.true = T
        M = T.copy()  # ... plus the noise of each tracker frame
        M[:3, 3] += self.noise * self.rng.normal(size=3)
        M[:3, :3] = Rotation.from_rotvec(np.radians(self.noise_deg) * self.rng.normal(size=3)).as_matrix() @ M[:3, :3]
        self.hist.append((self.t, M))
        still, avg, _ = pg.steady(list(self.hist))
        self.link.on_plate(Obj(data=json.dumps(
            {'stamp': self.t, 'T': M.reshape(-1).tolist(), 'T_avg': avg.reshape(-1).tolist(), 'fit': .85,
             'still_s': still, 'hand': '+x', 'tilt_deg': 25., 'source': 'track', 'lost': False, 'cam_dist_m': .3})))

    def servo(self, goal_fn, done_fn, vmax, amax, kp=2.5, vlin=None, fk=None, max_time=180., **_):
        v, t0, dt = np.zeros(6), self.t, .005
        while self.t - t0 < max_time:
            self.tick(dt)
            g = goal_fn(self.q, self.t - t0)
            goal = self.q if g is None else g
            r = done_fn(self.q, v, goal, self.t - t0)
            if r is not None:
                return r, self.q
            q, v = FC.servo_step(self.q, v, goal, dt, vmax, amax, kp)
            if vlin is not None:
                s = np.linalg.norm(fk(q)[:3, 3] - fk(self.q)[:3, 3]) / dt
                if s > vlin:
                    v = v * vlin / s
                    q = self.q + v * dt
            self.q = q
        return 'timeout', self.q

    def do(self, stage, *args):
        self.stage, self.stage_t = stage, self.t
        return getattr(self.ho, stage)(*args)

    def grab(self, tries=6):
        """The follow / approach / insert loop of main(). Returns (stages, G, seconds)."""
        log, t0 = [], self.t
        for _ in range(tries):
            res, _q = self.do('follow')
            log.append(res)
            if res != 'still':
                return log, None, self.t - t0
            res, d = self.do('approach')
            log.append(res)
            if res != 'ready':
                continue
            res, G = self.do('insert', d)
            log.append(res)
            if res == 'in':
                return log, G, self.t - t0
        return log, None, self.t - t0


class Hold(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, H, 'time', H.time)
        p = patch.object(H, 'say')
        p.start()
        self.addCleanup(p.stop)

    def test_takes_the_plate_from_an_unsteady_hand(self):
        for sway, noise, deg in ((.001, .0005, .5), (.002, .001, 1.), (.003, .0015, 1.5)):
            took = []
            for seed in range(8):
                w = World(seed, sway, noise, deg)
                log, G, s = w.grab()
                self.assertIsNotNone(G, (sway, seed, log))
                off = np.linalg.inv(w.true) @ G  # gripper in the plate's frame, true pose
                self.assertLess(w.passing, .0047, 'a fingertip would land on the plate')  # (85 - 75.5) / 2 mm
                self.assertLess(abs(off[2, 3] + pg.GRASP_INSERTION), .010, 'depth')
                took.append(s)
            print(f'sway {sway * 1000:.0f} mm, tracker {noise * 1000:.1f} mm / {deg} deg: 8/8 taken, '
                  f'median {np.median(took):.0f} s, slowest {max(took):.0f} s')

    def test_arm_stays_put_while_the_hand_only_trembles(self):
        w = World(3, .002, .001, 1., still_s=1e9, follow_time=6.)
        w.do('follow')
        q = w.q.copy()
        w.do('follow')
        self.assertLess(np.linalg.norm(ARM.fk(w.q)[:3, 3] - ARM.fk(q)[:3, 3]), .011)
        path, last = 0., ARM.fk(w.q)[:3, 3]
        step = w.tick

        def tick(dt):
            nonlocal path, last
            p = ARM.fk(w.q)[:3, 3]
            path, last = path + np.linalg.norm(p - last), p
            step(dt)
        w.tick = tick
        w.do('follow')
        print(f'arm travel in 6 s with a trembling hand: {path * 1000:.0f} mm')
        self.assertLess(path, .025)

    def test_follows_a_real_move(self):
        w = World(1, moves=[('follow', 4., (.06, .0, .0))], still_s=1e9, follow_time=12.)
        w.do('follow')
        F = ARM.fk(w.q)
        aim = np.linalg.inv(w.true) @ F
        self.assertLess(abs(aim[0, 3] + .015), .012)  # above the free half again, after the 60 mm move
        self.assertLess(abs(aim[2, 3] - .18), .012)

    def test_backs_off_when_the_plate_moves_away(self):
        w = World(2, moves=[('approach', .5, (.0, .03, .0))])
        self.assertEqual(w.do('follow')[0], 'still')
        self.assertIn('moved', w.do('approach')[0])

    def test_insert_limits(self):
        for dp, ok in (((.008, 0, 0), True), ((0, .006, 0), True), ((0, .025, 0), False), ((.03, 0, 0), False),
                       ((0, 0, .015), False)):
            w = World(4, .0005, .0005, .5, moves=[('insert', .3, dp)])
            self.assertEqual(w.do('follow')[0], 'still')
            res, d = w.do('approach')
            self.assertEqual(res, 'ready')
            res, G = w.do('insert', d)
            self.assertEqual(res == 'in', ok, (dp, res))
        # the fingertips reach the face after ~1.7 s: a plate that is off across the jaw then must not be hit from
        # above; the same move once they are beside the plate is fine (the closing jaw centres it)
        for after, dp, ok in ((1.15, (0, .009, 0), False), (1.15, (.009, 0, 0), True), (2.3, (0, .009, 0), True)):
            w = World(4, .0003, .0003, .3, moves=[('insert', after, dp)], slide_in_m=0.)
            w.do('follow')
            res, d = w.do('approach')
            self.assertEqual(w.do('insert', d)[0] == 'in', ok, (after, dp))


T_TCP = pg.make_T(np.eye(3), np.array([0, 0, .1422]))


def grip(across, along, dz, yaw, pitch):
    """Plate in the gripper (tool0): off-centre (m), deeper/shallower, turned and pitched about the jaw axis (deg)."""
    T = pg.tool0_top_frame([np.sin(np.radians(yaw)), np.cos(np.radians(yaw)), 0], [across, along, 0], dz, T_TCP)
    T[:3, :3] = Rotation.from_rotvec([np.radians(pitch), 0, 0]).as_matrix() @ T[:3, :3]
    return T


class RoughGrab(unittest.TestCase):
    def setUp(self):
        p = patch.object(H, 'say')
        p.start()
        self.addCleanup(p.stop)

    def test_arm_a_measures_a_rough_grab(self):
        """Wrist estimate wrong by up to 20 mm / 8 deg; arm A's camera must still find the real grip."""
        rng, worst = np.random.default_rng(0), 0.
        m, _, _ = pg.plate_model(2.0)
        face = m[m[:, 2] == 0]
        for true, est in (((.001, -.030, .002, 5, 6), (0, -.012, 0, 0, 0)), ((-.002, .000, -.004, -7, -8), (0, -.015, 0, 0, 0)),
                          ((.000, .033, .000, 183, 4), (0, .015, 0, 180, 0)), ((.002, -.015, .003, 2, 0), (.004, -.014, 0, 0, 0))):
            Tt, Te = grip(*true), grip(*est)
            Tw = pg.make_T(Rotation.from_euler('xyz', [160, 20, 40], degrees=True).as_matrix(), np.array([.9, .8, .55]))
            ho = H.Handover.__new__(H.Handover)
            ho.a = Obj(min_overview_fit=.5, grip_spread_mm=3.)
            ho.T_tool0_tcp, ho.poly, ho.link = T_TCP, POLY, Mock()
            ho.c = Mock(snapshot=Mock(return_value=(np.zeros(6), 0.)))
            ho.tcp_world = lambda q: Tw @ T_TCP
            Tb = pg.bottom_frame(Tw @ Tt)

            def frames(topic, n):
                out = []
                for _ in range(n):
                    P = face @ Tb[:3, :3].T + Tb[:3, 3]
                    fing = rng.uniform([-.05, -.011, -.02], [.05, .011, .002], (800, 3))
                    fing = fing[np.abs(fing[:, 0]) > .039]
                    P = np.vstack([P, fing @ (Tw @ T_TCP)[:3, :3].T + (Tw @ T_TCP)[:3, 3]])
                    P = P + rng.normal(0, .003, (len(P), 1)) * Tb[:3, 2] + rng.normal(0, .001, P.shape)
                    out.append((P, Tb[:3, 3] + Tb[:3, 2] * .38))
                return out
            ho.camera_frames = frames
            r = ho.measure_grip(Te, 'topic', 'cam')
            e = np.linalg.norm(r['T'][:3, 3] - Tt[:3, 3])
            ang = np.degrees(pg.pose_delta(r['T'], Tt)[1])
            worst = max(worst, e)
            self.assertGreater(r['T'][:3, 0] @ Tt[:3, 0], .9, 'round end')
            self.assertLess(e, .0035, true)
            self.assertLess(ang, 3., true)
        print(f'arm A grip measurement: worst centre error {worst * 1000:.1f} mm')

    def test_place_corrects_the_measured_grip(self):
        """Off-centre, turned and tilted in the gripper -> centre on the seat, flat, round end right."""
        goal = PP.dict_to_T(PP.yaml.safe_load(open('calibration/place_goal.yaml'))['T_fixture_obj'])
        seat = PP.cc.make_T(Rotation.from_euler('xyz', [1, 2, 130], degrees=True).as_matrix(), np.array([.95, .97, .186]))
        q = Rotation.from_matrix(seat[:3, :3]).as_quat()
        seat_d = {'translation': seat[:3, 3].tolist(), 'rotation_xyzw': q.tolist()}
        ho = H.Handover.__new__(H.Handover)
        ho.a = Obj(max_hand_tilt=10., max_wrist_tilt=8., max_disagree=.03, max_dz=.008)
        ho.T_tool0_tcp, ho.link = T_TCP, Mock()
        flat_h = None
        for g in ((0, 0, 0, 0, 0), (.001, -.030, .002, 5, 7), (-.002, .012, -.004, -8, -9), (0, .02, 0, 184, 5)):
            T = grip(*g)
            a, c, dz, tilt = pg.tool_plate(T, T_TCP)
            # tool_plate gives dz at the plate centre
            wrist = {'a_tool': a.tolist(), 'c_tool_m': (c + [.004, .008, 0]).tolist(), 'dz_m': dz, 'info': 'w', 'tilt_deg': 1.}
            hand = ho.final_grip(wrist, {'T': T, 'a': a, 'c': c, 'dz': dz, 'tilt': tilt, 'margin': .2, 'info': 'A'})
            ho.check_hand(hand)
            hand = PP.yaml.safe_load(PP.yaml.safe_dump(hand))  # through last_cover_in_hand.yaml
            f = PP.AutoFlip(Mock(), 'world', 'arm_b_tool0', 'jaw', T_TCP)
            f.hand = {'a': np.array(hand['a_tool']), 'c': np.array(hand['c_tool_m']), 'dz': hand['dz_m'],
                      'n': hand['n_tool'], 'z_face': hand['z_face_m'], 'source': 'handover', 'info': 'x'}
            f.update = lambda: None
            Tp, text = f.place(seat @ goal, seat)
            self.assertIsNotNone(Tp, text)
            x, y, h, yaw, lean = pg.place_error(seat, Tp @ T)  # with the TRUE grip
            flat_h = h if flat_h is None else flat_h
            self.assertLess(np.hypot(x, y), .3, g)
            self.assertLess(abs(yaw), 1., g)
            self.assertLess(lean, 1.5, g)   # the taught tool itself is 1.1 deg off the seat normal
            self.assertLess(abs(h - flat_h), .5, g)
            low = [(np.linalg.inv(seat) @ P @ T_TCP @ PP.FINGERTIPS)[2].min() * 1000 for P in (Tp, seat @ goal)]
            self.assertGreaterEqual(low[0] + f.raise_m * 1000, low[1] - PP.FINGER_MARGIN_MM - 1e-6, 'fingertips')
            e = ho.place_error(Tp @ T_TCP, hand, seat_d, 'planned place')
            self.assertLess(np.hypot(e[0], e[1]), .3, g)
            self.assertLess(e[4], 1.5, g)

    def test_refuses_bad_grips(self):
        ho = H.Handover.__new__(H.Handover)
        ho.a = Obj(max_hand_tilt=10., max_wrist_tilt=8., max_disagree=.03, max_dz=.008)
        ho.T_tool0_tcp, ho.link = T_TCP, Mock()
        w = {'a_tool': [0, 1, 0], 'c_tool_m': [0, 0, 0], 'dz_m': 0., 'tilt_deg': 9.}
        with self.assertRaisesRegex(RuntimeError, 'not placing'):
            ho.final_grip(w, None)
        for g in ((0, .05, 0, 0, 0), (0, 0, 0, 0, 15)):
            T = grip(*g)
            a, c, dz, tilt = pg.tool_plate(T, T_TCP)
            with self.assertRaisesRegex(RuntimeError, 'not placing'):
                ho.final_grip(w, {'T': T, 'a': a, 'c': c, 'dz': dz, 'tilt': tilt, 'margin': 1., 'info': ''})

    def test_deep_grasp_is_released_higher(self):
        T = np.diag([1., -1, -1, 1])
        T[2, 3] = .1607
        self.assertEqual(PP.finger_raise(T, T, T_TCP), 0.)
        for deeper, more in ((.002, 0.), (.0058, .0028), (.008, .005)):
            L = T.copy()
            L[2, 3] -= deeper
            self.assertAlmostEqual(PP.finger_raise(L, T, T_TCP), more, places=6)


class Prompts(unittest.TestCase):
    """Every approval is Enter alone (anything else aborts), whatever phrase the prompt shows."""

    def test_enter_is_enough(self):
        mods = [H.__dict__['gate'], FULL_GRASP.gate]
        for gate in mods:
            for phrase in ('', 'START', 'EXECUTE ARM B GRASP'):
                for typed, ok in (('\n', True), ('no\n', False)):
                    r, w = os.pipe()
                    os.write(w, typed.encode())
                    with os.fdopen(r) as stdin, patch.object(sys, 'stdin', stdin), patch('builtins.print'), \
                            patch.dict(gate.__globals__, {'rclpy': Obj(ok=lambda: True, spin_once=lambda *a, **k: None)}):
                        if ok:
                            gate(None, phrase)
                        else:
                            with self.assertRaises(RuntimeError):
                                gate(None, phrase)
                    os.close(w)


SEAT = {'parent': 'world', 'child': 'place_fixture', 'translation': [0.9463, 0.9663, 0.1857],
        'rotation_xyzw': [0.00233759, 0.01350699, 0.88076898, -0.47334775]}


class MainFlow(unittest.TestCase):
    """tasks.handover main() from the search to the release with scripted arms and cameras; the grip goes through the
    real last_cover_in_hand.yaml and the real place planner code."""

    def go(self, true=(.001, -.024, -.003, 4, 6), arm_a=True, overview=False, approach=('moved 20 mm', 'ready', 'ready'),
           close=('miss', 'ok'), version=2, features=1, stale=False, argv=()):
        T, est = grip(*true), grip(true[0], true[1] + .006, true[2], true[3], 0)
        said, gates, moves = [], [], []
        approach, close = iter(approach), iter(close)
        a_, c_, dz_, tilt_ = pg.tool_plate(est, T_TCP)
        wrist = {'a_tool': a_.tolist(), 'c_tool_m': c_.tolist(), 'dz_m': dz_, 'tilt_deg': 1., 'source': 'handover',
                 'time': 0., 'info': 'wrist'}
        seen = None
        if arm_a or overview:
            a_, c_, dz_, tilt_ = pg.tool_plate(T, T_TCP)
            seen = {'T': T, 'a': a_, 'c': c_, 'dz': dz_, 'tilt': tilt_, 'margin': .2, 'info': 'arm A'}
        goal = PP.dict_to_T(PP.yaml.safe_load(open(os.path.join(ROOT, 'calibration/place_goal.yaml')))['T_fixture_obj'])
        seat = pg.make_T(Rotation.from_quat(SEAT['rotation_xyzw']).as_matrix(), np.array(SEAT['translation']))
        c = Mock(snapshot=Mock(return_value=(np.zeros(6), .87)), open_jaw=Mock(return_value=1.))
        c.move.side_effect = lambda *k: moves.append('move')
        where = {'tcp': np.eye(4)}
        link = Mock(msg={'v': version}, joints={H.JAW_B: 1.}, place={}, spin=lambda s: None)
        link.plate.return_value = {'T': PLATE, 'T_avg': PLATE, 'hand': '+x', 'tilt_deg': 25., 'cam_dist_m': .3, 'still_s': 3.}

        class Fake(H.Handover):
            def __init__(self, a, link, model, planner, limits):
                self.a, self.link, self.poly, self.T_tool0_tcp = a, link, POLY, T_TCP
                self.T_wb = np.eye(4)
                self.retry_ref, self.seat_job, self.qa_park, self.a_zone = None, None, np.zeros(6), False

            def controller(self, cfg):
                self.c = c
                return c

            def alive(self, s=0):
                pass

            def seat_first(self, out):
                self.seat_job = Mock(poll=Mock(return_value=0))

            def seat_job_state(self):
                return {'ok': True, 'captured': True, 'message': 'matched'}

            def follow(self):
                return 'still', None

            def approach(self):
                r = next(approach)
                return r, ({'T': PLATE, 'hand': '+x'} if r == 'ready' else None)

            def insert(self, d):
                return 'in', np.eye(4)

            def back_out(self, gap):
                moves.append('back')

            def close(self):
                if next(close) == 'miss':
                    raise H.MissedPlate('closed next to the plate')
                return .87

            def measure_in_hand(self, d, G):
                return dict(wrist)

            def grip_with_arm_a_at_engine(self, T_est):
                if not arm_a:
                    raise RuntimeError('no pose where arm B can show the plate')
                return seen

            def overview_frames(self, n=1, timeout=8.):
                if not overview:
                    raise RuntimeError('no point cloud')
                return [(None, np.zeros(3))]

            def tcp_world(self, q):
                return where['tcp']

            def qa(self):
                return np.zeros(6)

            state = lambda self: {}  # noqa: E731
            a_park = lambda self: None  # noqa: E731
            check_b_path = lambda self, qs: None  # noqa: E731

            def plan_a_to_seat(self, b_also=()):
                raise RuntimeError('not in this test')

        def spin_once(node, timeout_sec=0.):
            """The place planner terminal: reads the grip, publishes the place (12 mm lower, --offset-mm 5.6 0, 1.5 deg)."""
            clock[0] += .1
            if not os.path.exists('hand.yaml'):
                return
            h = PP.yaml.safe_load(open('hand.yaml'))
            f = PP.AutoFlip(Mock(), 'world', 'arm_b_tool0', 'jaw', T_TCP)
            f.hand = {'a': np.array(h['a_tool']), 'c': np.array(h['c_tool_m']), 'dz': h['dz_m'], 'n': h.get('n_tool'),
                      'z_face': h.get('z_face_m'), 'source': 'handover', 'info': 'handover: ' + h['info']}
            f.update = lambda: None
            Tp, text = f.place(seat @ goal, seat)
            Tp = Tp.copy()
            Tp[:3, 3] += seat[:3, 2] * (f.raise_m - .012)
            Tp = PP.placement_correction(seat, [5.6 + (9. if stale else 0.), 0.], 1.5) @ Tp
            with open('calibration/last_place.yaml', 'w') as fh:
                PP.yaml.safe_dump({'offset_mm': [5.6, 0.], 'yaw_offset_deg': 1.5}, fh)
            where['tcp'] = Tp @ T_TCP
            link.place.update(status=(clock[0], text), wp=(clock[0], Obj(header=Obj(frame_id='arm_b_base'), poses=[where['tcp']] * 3)))

        clock = [1000.]
        n = 12
        traj = Obj(time=np.linspace(0, 3, n), q=np.zeros((n, 6)), tcp=np.stack([np.eye(4)] * n), stage=np.repeat([0, 1, 2], 4))
        node = Mock(count_publishers=Mock(return_value=features))
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                os.mkdir('calibration')
                for name, d in (('config.yaml', {'arms': {}}), (H.CAL, {'place_fixture': SEAT}),
                                (str(H.SCENE), {'engine': {'xy_mm': [900., 1080.], 'size_mm': [200, 200], 'top_z_mm': 200}})):
                    with open(name, 'w') as f:
                        PP.yaml.safe_dump(d, f)
                fakes = dict(say=lambda t: said.append(str(t)), gate=lambda node, phrase: gates.append(phrase),
                             rclpy=Mock(ok=lambda: True, spin_once=spin_once), Node=Mock(return_value=node),
                             Link=Mock(return_value=link), SignalHandlerOptions=Mock(), preflight=lambda link: [], Handover=Fake,
                             RobotKinematics=Mock(return_value=Obj(names=[])), MotionLimits=Mock(),
                             TrajectoryPlanner=Mock(return_value=Obj(plan=lambda q, t: traj)), run=Mock(),
                             set_state=lambda *k: None, pose_to_T=lambda x: x, IN_HAND_PATH='hand.yaml',
                             HANDOVER_PATH='active.yaml',
                             time=Obj(time=lambda: clock[0], monotonic=lambda: clock[0], sleep=lambda s: None,
                                      strftime=lambda f: 'run'))
                stop = None
                with patch.multiple(H, **fakes), patch.object(sys, 'argv', ['handover', '--execute', '--hand', *argv]), \
                        patch.object(sys, 'stdin', Mock(isatty=lambda: True)):
                    try:
                        H.main()
                    except SystemExit as err:
                        stop = str(err)
                grips = [os.path.join(d, f) for d, _, fs in os.walk('.') for f in fs if f == 'grip.yaml']
                saved = PP.yaml.safe_load(open(grips[0])) if grips else None
            finally:
                os.chdir(cwd)
        self.assertTrue(all(g == '' for g in gates), f'typed phrases: {gates}')
        return Obj(text='\n'.join(said), gates=len(gates), stop=stop, released=c.open_jaw.called, moves=moves, saved=saved)

    def test_rough_grab_to_place(self):
        r = self.go()
        self.assertIsNone(r.stop, r.text)
        self.assertTrue(r.released, r.text)
        self.assertIn('trying again (1/3)', r.text)          # one miss is not the end
        self.assertIn('Handover complete', r.text)
        self.assertIn('goes in tilted', r.text)              # 6 deg in the hand: the operator is told
        x, y, _, yaw, lean = r.saved['planned_error']        # the plate's TRUE offset was put right, plus the
        self.assertLess(np.hypot(x - 5.6, y), .5)            # deliberate --offset-mm 5.6 0 / --yaw-offset-deg 1.5
        self.assertLess(abs(yaw - 1.5), .6)
        self.assertLess(lean, 2.)
        print('Enter prompts in a normal run:', r.gates)

    def test_arm_a_fails_falls_back(self):
        """Used to crash with the plate in the gripper: 'except ... as e' deleted the engine position e."""
        r = self.go(arm_a=False)
        self.assertIsNone(r.stop, r.text)
        self.assertIn('only the wrist camera estimate is left', r.text)
        self.assertTrue(r.released)

    def test_stops_before_the_engine(self):
        r = self.go(stale=True)
        self.assertIn('The planned place would be 9 mm', r.stop)
        self.assertFalse(r.released)
        self.assertNotIn('move', r.moves)

    def test_old_terminals_are_named(self):
        self.assertIn('the plate tracker', self.go(version=1).stop)
        self.assertIn('the place planner', self.go(features=0).stop)

    def test_gives_up_with_a_reason(self):
        self.assertIn('Missed the plate 3 times', self.go(approach=['ready'] * 3, close=['miss'] * 3).stop)
        self.assertIn('cannot come in', self.go(approach=['cannot come in from here: no IK'] * 5).stop)

    def test_streamlined_asks_less(self):
        self.assertLess(self.go(argv=['--streamlined']).gates, self.go().gates)


class Steady(unittest.TestCase):
    def test_one_bad_frame_does_not_reset(self):
        h = [(k * .1, PLATE.copy()) for k in range(30)]
        h[-1][1][0, 3] += .03
        self.assertLess(pg.still_seconds(h), .1)
        s, T, _ = pg.steady(h)
        self.assertGreater(s, 2.5)
        self.assertLess(np.linalg.norm(T[:3, 3] - PLATE[:3, 3]), .001)

    def test_moving_hand_is_not_still(self):
        h = []
        for k in range(40):
            T = PLATE.copy()
            T[0, 3] += .05 * k * .1
            h.append((k * .1, T))
        self.assertLess(pg.steady(h)[0], .5)

    def test_flipped_frames_average(self):
        h = [(k * .1, PLATE @ np.diag([-1., -1, 1, 1]) if k % 2 else PLATE.copy()) for k in range(20)]
        s, T, _ = pg.steady(h)
        self.assertGreater(s, 1.8)
        self.assertLess(pg.pose_delta(T, PLATE)[1], .01)


if __name__ == '__main__':
    unittest.main()
