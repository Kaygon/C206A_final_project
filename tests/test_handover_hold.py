"""Tests of tasks.handover without ROS or a robot: whole runs (handover_sim: the real main() with simulated arms, hand and
cameras), the tracker with fingers over the plate, the grip measurement and what the place makes of it, the straight moves,
the collision checks and the seat match. The noise levels are assumptions, not measurements.
  PYTHONPATH=. python3 -m unittest tests.test_handover_hold      (or: python3 tests/test_handover_hold.py), ~2 min"""
import importlib.util
import json
import os
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import handover_sim as sim  # noqa: E402
from handover_sim import BOXES, H, M, P, PP, POLY, QA, QB, Sim, joints, pg, plate_pose, random_hold  # noqa: E402

PLATE = plate_pose((1.0, .5, .48), 25, 30, 30)


class WholeRun(unittest.TestCase):
    """main() from the first Enter to the release. The place planner is told to place 5.6 mm / 1.5 deg off on purpose."""

    def check(self, s, prompts=3):
        self.assertIsNone(s.stop, s.text)
        self.assertIsNotNone(s.error, s.text)
        self.assertLess(s.miss_mm(), 2.)
        self.assertLess(abs(s.error[3] - 1.5), 2.)   # turned
        self.assertLess(s.error[4], 4.)              # tilted
        self.assertEqual(len(s.gates), prompts, s.text)
        self.assertTrue(all(g == '' for g in s.gates), 'a prompt that wants more than Enter')
        self.assertNotIn('E-stop', s.text.replace('hand on the E-stop', ''))  # run_home would take it for an emergency

    def test_takes_it_and_places_it(self):
        runs = [random_hold(k, wide).go() for k, wide in ((0, False), (1, False), (2, False), (4, False), (0, True), (1, True))]
        for s in runs:
            self.check(s)
            self.assertFalse(s.by_hand, s.text)
            self.assertLess(s.slowest_tick, .025, 'too slow for the 50 ms loop')
        print(f'{len(runs)} runs: {", ".join(f"{s.t - 100:.0f}" for s in runs)} s, worst place '
              f'{max(s.miss_mm() for s in runs):.1f} mm off, slowest tick {max(s.slowest_tick for s in runs) * 1000:.0f} ms')

    @patch.object(sim, 'QB', QB - [0, 0, 0, 0, 0, 2 * np.pi])  # tuned with this start pose (random numbers)
    def test_the_hand_moves_on(self):
        """It comes from the side, stops, and jumps 7 cm away just when arm B goes in: arm B comes again."""
        s = Sim(moves=lambda t: np.array([.2, .1, .05]) * max(0., 1 - t / 7) + np.array([.07, 0, 0]) * np.clip(t - 13., 0, 1)).go()
        self.check(s)
        self.assertIn('once more', s.text)

    def test_the_camera_loses_it(self):
        s = Sim(hidden=(8., 18.)).go()  # someone stands in between: arm B goes back to its start and finds it again
        self.check(s)
        self.assertIn('lost the plate, goes back', s.text)
        self.assertFalse(s.by_hand, s.text)

    def test_put_in_by_hand(self):
        s = Sim(argv=['--give']).go()
        self.check(s, prompts=4)
        s = Sim(plate_pose((1.1, .15, .30), 10, 0, 0), argv=['--wait-plate', '5']).go()  # nowhere near the camera
        self.assertIn('found the plate', s.text)  # it looks around, sees it there and takes it from the hand
        self.check(s)
        s = Sim(hidden=(0., 80.), argv=['--look-s', '25']).go()  # never seen
        self.assertIn('does not see the plate', s.text)
        self.check(s, prompts=4)

    def test_overhead_frame(self):
        """Robot, 12/22: from HOME (wrist 3 at 336 deg) every way to this seat ran into the overhead frame. Now there is one."""
        from handover_sim import seat_pose
        s = Sim(engine_mm=(796., 1222.), seat=seat_pose(.8708, 1.1358, 120.), argv=['--give'])

        def put_in():
            x = np.array([0., -1., 0.])
            return pg.make_T(np.column_stack([x, np.cross([0, 0, -1.], x), [0, 0, -1.]]), np.array([0., -.0067, .0008]))
        s.put_in = put_in
        self.check(s.go(), prompts=4)

    def test_only_the_rim_is_seen(self):
        """The smooth white face has no texture: the camera often sees only a broken ring (12/22)."""
        rng = np.random.default_rng(0)
        d = np.linalg.norm(POLY - np.roll(POLY, 1, 0), axis=1)
        for k in range(8):
            T = pg.make_T(Rotation.from_euler('zx', [40 * k, 10], degrees=True).as_matrix(), np.array([.8, .4, .4]))
            n = 900
            i = rng.choice(len(POLY), n, p=d / d.sum())
            edge = np.roll(POLY, 1, 0)[i] + rng.random((n, 1)) * (POLY - np.roll(POLY, 1, 0))[i]
            ring = edge * (1 - rng.uniform(0, .008, (n, 1)) / .045)
            gone = np.arctan2(ring[:, 1], ring[:, 0])
            ring = ring[np.abs(gone - rng.uniform(-2, 2)) > .25]  # a gap
            P = np.column_stack([ring, rng.normal(0, .0012, len(ring))]) @ T[:3, :3].T + T[:3, 3]
            start = T @ pg.make_T(Rotation.from_euler('z', rng.uniform(-8, 8), degrees=True).as_matrix(), rng.uniform(-.006, .006, 3))
            got, q = pg.track(P, start, '?', POLY)
            self.assertIsNotNone(got, q)
            dist, ang = pg.pose_delta(got, T)
            self.assertLess(dist, .004)
            self.assertLess(np.degrees(ang), 4.)

    @patch.object(sim, 'QB', QB - [0, 0, 0, 0, 0, 2 * np.pi])  # tuned with this start pose (random numbers)
    def test_learns_the_middle_of_the_jaw(self):
        """Arm B's camera sees everything 6 mm beside where it is, the fingers have 4.7 mm of room: they land on the plate, you
        put it in by hand, and from then on arm B takes it at the first try."""
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, 'jaw_centre.yaml')
            s = Sim(camera_off=.006, jaw_file=f).go()
            self.check(s, prompts=4)
            self.assertTrue(s.by_hand and s.hits, s.text)
            self.assertAlmostEqual(s.learned[0], .006, delta=.0015)
            for seed in (1, 2):
                s = Sim(camera_off=.006, jaw_file=f, seed=seed).go()
                self.check(s)
                self.assertFalse(s.by_hand or s.hits, s.text)
        s = Sim(camera_off=.006, argv=['--jaw-offset-mm', '6']).go()
        self.check(s)
        self.assertFalse(s.by_hand or s.hits, s.text)

    def test_jaw_pictures_from_ros(self):
        """The real watch_jaw / jaw_views (the rehearsal replaces them), with rclpy's own check of the callback."""
        import inspect
        import numpy as np
        from types import SimpleNamespace as Obj
        from tasks import handover as H
        got = {}

        def subscribe(typ, topic, callback, qos):
            inspect.signature(callback).bind(object())  # what rclpy does
            got['callback'] = callback
            return 'sub'
        P = np.random.default_rng(0).normal(size=(50, 3)).astype('<f4')
        cloud = Obj(fields=[Obj(name=n, offset=4 * i) for i, n in enumerate('xyz')], data=P.tobytes(), height=1, width=50,
                    point_step=12, row_step=600, header=Obj(frame_id='cam'))
        node = Obj(create_subscription=subscribe, destroy_subscription=lambda sub: got.update(closed=sub))
        ho = H.Handover.__new__(H.Handover)
        ho.link = Obj(node=node, lookup=lambda a, b: np.eye(4))
        ho.watch_jaw()
        for _ in range(6):
            got['callback'](cloud)
        views = ho.jaw_views()
        self.assertEqual((len(views), views[0].shape, got['closed']), (4, (50, 3), 'sub'))
        np.testing.assert_allclose(views[0], P, atol=1e-6)

    def test_help_with_the_height(self):
        """The real coach(): it says too low / too high / good while the program waits for Enter."""
        import contextlib
        import io
        from types import SimpleNamespace as Obj
        from tasks import handover as H
        got, x = {}, np.random.default_rng(0).uniform(-1, 1, (4000, 2)) * (.037, .05)
        ho = H.Handover.__new__(H.Handover)
        ho.T_tool0_tcp = np.eye(4)
        ho.T_tool0_tcp[2, 3] = .1422
        ho.link = Obj(lookup=lambda a, b: np.eye(4), node=Obj(
            create_subscription=lambda typ, topic, callback, qos: got.update(cb=callback) or 'sub',
            destroy_subscription=lambda sub: got.update(closed=sub)))

        def picture(f):
            P = np.column_stack([x, np.full(len(x), .1422 + f)]).astype('<f4')
            return Obj(fields=[Obj(name=n, offset=4 * i) for i, n in enumerate('xyz')], data=P.tobytes(), height=1, width=len(P),
                       point_step=12, row_step=12 * len(P), header=Obj(frame_id='cam'))

        def ask():
            for f in (.025, -.007, .005, .3):
                time.sleep(.55)
                got['cb'](picture(f))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ho.coach(ask)
        self.assertEqual([w for line in out.getvalue().splitlines() for w in ('LOW', 'HIGH', 'GOOD', 'no plate') if w in line],
                         ['LOW', 'HIGH', 'GOOD', 'no plate'], out.getvalue())
        self.assertEqual(got['closed'], 'sub')

    def test_practice(self):
        """--grab-only: the first round measures the middle of the jaw with the plate put in by hand, then arm B takes it."""
        s = Sim(camera_off=-.006, argv=['--grab-only']).go()  # goes on until the simulation gives up
        self.assertIn('First round', s.text)
        self.assertGreaterEqual(s.text.count('Grab worked'), 4, s.text)
        self.assertEqual(s.text.count('sure way'), 1, s.text)
        self.assertLessEqual(s.hits, 1, s.text)  # 4+ grabs; the hand's sway differs with this computer's speed

    @patch.object(sim, 'QB', QB - [0, 0, 0, 0, 0, 2 * np.pi])  # tuned with this start pose (random numbers)
    def test_busy_computer(self):
        """The 5 ms loop misses its deadline again and again: the arm stops, waits a second and goes on."""
        stops = 0
        for seed in (2, 5):
            s = Sim(seed=seed, hiccups=.25).go()
            self.check(s)
            stops += s.stops
        self.assertGreater(stops, 2)

    def test_arm_a_sees_nothing(self):
        s = Sim(arm_a_blind=True, argv=['--grip-check', 'arm_a']).go()
        self.assertIn('only the wrist camera estimate is left', s.text)
        self.assertIsNotNone(s.error, s.text)
        self.assertEqual(len(s.gates), 4)

    def test_stops_before_the_engine(self):
        s = Sim(stale_offset=9.).go()  # the place planner says something else than it does
        self.assertIn('The planned place would be 9 mm', s.stop)
        self.assertIsNone(s.error)
        self.assertIn('still in the gripper', s.text)

    def test_old_terminals_are_named(self):
        self.assertIn('the plate tracker', Sim(tracker=2).go().stop)
        self.assertIn('the place planner', Sim(features=0).go().stop)


class Tracker(unittest.TestCase):
    """The real plate tracker on made-up camera clouds: a thumb, or four fingers across one end of the plate."""

    def cloud(self, T, cam, cover, half, side, rng):
        """(SAM3's points of the cover, all points of the camera), world."""
        s = 1. if side == '+x' else -1.
        end = POLY[:, 0].max() if s > 0 else POLY[:, 0].min()
        hidden = (s * (end - sim.FACE[:, 0]) < cover) & (np.abs(sim.FACE[:, 1]) < half)
        u = rng.uniform
        fingers = np.column_stack([end - s * u(0, cover, 900), u(-half, half, 900), u(.006, .016, 900)])
        palm = np.column_stack([end + s * u(0, .09, 3000), u(-.04, .04, 3000), u(-.02, .02, 3000)])
        table = np.column_stack([u(-.2, .2, 3000), u(-.2, .2, 3000), np.full(3000, -.22)])

        def seen(Q):
            W = Q @ T[:3, :3].T + T[:3, 3]
            v = W - cam
            return W + v / np.linalg.norm(v, axis=1, keepdims=True) * rng.normal(0, .0015, (len(W), 1))
        face = sim.FACE[~hidden]
        return seen(face), seen(np.vstack([face, fingers, palm, table]))

    def follow(self, cover, half, side, seed):
        """4 s of SAM3 at 1 Hz and the camera at 10 Hz. Returns the messages that say 'ready to take'."""
        PT = sys.modules['perception.plate_tracker']
        rng, clock, out = np.random.default_rng(seed), [1000.], []
        T = pg.make_T(Rotation.from_euler('zxz', [rng.uniform(0, 360), rng.uniform(0, 45), rng.uniform(0, 360)],
                                          degrees=True).as_matrix(), np.array([.7, .4, .4]))
        cam = T[:3, 3] + .3 * T[:3, 2]
        with patch.multiple(PT, time=Obj(time=lambda: clock[0]), xyz_of=lambda msg, max_points=0: msg.P - cam,
                            String=lambda data='': Obj(data=data), Buffer=Mock(), TransformListener=Mock()), \
                patch.object(PT.Node, '__init__', lambda self, *a, **k: None), \
                patch.multiple(PT.PlateTracker, create=True, publish_rviz=Mock(), create_subscription=Mock(),
                               create_publisher=lambda *a, **k: Obj(publish=out.append), create_timer=Mock(), get_logger=Mock()):
            t = PT.PlateTracker(PT.arguments([]))
            t.lookup = lambda frame, stamp: pg.make_T(np.eye(3), cam)
            for k in range(40):
                clock[0] += .1
                stamp = Obj(sec=int(clock[0]), nanosec=int(clock[0] % 1 * 1e9))
                for turn, handler, Q in zip((k % 10 == 0, True), (t.on_sam3, t.on_raw), self.cloud(T, cam, cover, half, side, rng)):
                    if turn:
                        handler(Obj(P=Q, width=len(Q), header=Obj(stamp=stamp, frame_id='c')))
        msgs = [json.loads(m.data) for m in out if hasattr(m, 'data')]
        lane = {'+x': 0, '-x': 2}
        return [d for d in msgs if not d.get('lost') and d.get('source') == 'track' and d['still_s'] >= 1. and d['fit'] >= .6
                and d['hand'] in lane and d['lanes'][lane[d['hand']]] <= M.HT.LANE_POINTS], T

    def test_fingers_over_one_end(self):
        """SAM3's piece of a plate held with four fingers is nearly square: its long axis flipped 90 deg every second, and
        the plate was never still (0 of 16 were ever ready with 28 mm and more covered)."""
        for name, cover, half in (('thumb', .028, .011), ('fingers', .028, .036), ('fingers', .045, .036)):
            for seed in range(4):
                side = '+x' if seed % 2 else '-x'
                ready, T = self.follow(cover, half, side, seed)
                self.assertGreater(len(ready), 5, (name, cover, seed))
                self.assertEqual({d['hand'] for d in ready}, {side}, (name, cover, seed))
                dist, ang = pg.pose_delta(np.array(ready[-1]['T_avg']).reshape(4, 4), T)
                self.assertLess(dist, .006, (name, cover, seed))
                self.assertLess(np.degrees(ang), 5., (name, cover, seed))


class StraightMoves(unittest.TestCase):
    def test_pace(self):
        kin = sim.kinematics(sim.URDF, 'arm_b_base', 'arm_b_tcp')
        G = kin.fk(QB)
        G[2, 3] -= .15
        traj = M.TP.TrajectoryPlanner(kin, .5, .8).plan_cartesian_trajectory(QB, G, stage=0)
        curve, dur = M.HT.paced(traj.q, traj.tcp[:, :3, 3], .08, .01, first=.02, last=.03)
        t = np.arange(0, dur + .02, .02)
        q = np.array([curve(x) for x in t])
        z = np.array([kin.fk(x)[2, 3] for x in q])
        v = -np.diff(z) / .02
        self.assertTrue(np.allclose(q[0], QB) and np.allclose(q[-1], traj.q[-1]))
        self.assertLess(v.max(), .083)
        self.assertGreater(v.max(), .07)
        self.assertLess(v[(z[0] - z[1:] < .019) | (z[1:] - z[-1] < .029)].max(), .0115)
        self.assertLess(np.abs(np.diff(q, axis=0)).max() / .02, .46)
        self.assertLess(np.abs(np.diff(v)).max() / .02, .5, 'jerky')
        self.assertLess(dur, float(traj.time[-1]) * 1.5)


class Boxes(unittest.TestCase):
    def test_whole_paths_like_single_poses(self):
        """The checks over whole paths give the same answer as one pose at a time, and enough of both kinds."""
        rng, found = np.random.default_rng(0), [0, 0]
        for k in range(60):
            arm = ('arm_a', 'arm_b')[k % 2]
            q0 = (QA if arm == 'arm_a' else QB) + rng.normal(0, .35, 6)
            qs = q0 + np.linspace(0, 1, 25)[:, None] * rng.normal(0, .8, 6)
            st = joints(QA + rng.normal(0, .4, 6), QB + rng.normal(0, .4, 6))
            each = [{**st, **{f'{P}{arm}_joint{i}': float(v) for i, v in enumerate(q)}} for q in qs]
            gap = next((i for i, s in enumerate(each) if BOXES.gap_pairs(s, .3)), None)
            BOXES.self_problem = lambda *a, **k: None  # tested on its own below
            try:
                text = BOXES.path_problem(qs, arm, st, every=1, margin=.3)
            finally:
                del BOXES.self_problem
            self.assertEqual(text is None, gap is None)
            if gap is not None:
                self.assertIn(f'at {100 * gap / 24:.0f}% of the move', text)
            near0 = BOXES.frame_hits(each[0], arm, .03)
            beam = next((i for i, s in enumerate(each) for pair, z in BOXES.frame_hits(s, arm, .03).items()
                         if pair not in near0 or z > near0[pair] + .005), None)
            text = BOXES.ceiling_problem(qs, arm, st, .03, every=1)
            self.assertEqual(text is None, beam is None)
            if beam is not None:
                self.assertIn(f'at {100 * beam / 24:.0f}% of the move', text)
            found[0] += gap is not None
            found[1] += beam is not None
        self.assertTrue(all(5 < n < 55 for n in found), found)


    def test_does_not_fold_onto_itself(self):
        """Robot, 12/22: the grip check folded arm B's gripper to its own forearm (these are the joint angles)."""
        home, folded = np.radians([-32.5, 12.3, -112.6, -30.9, 66.8, 336.4]), np.radians([-53.7, -79.8, -64.7, -31.2, 162.4, 342.7])
        st = joints(QA, home)
        way = home + np.linspace(0, 1, 50)[:, None] * (folded - home)
        self.assertIn('fold onto itself', BOXES.path_problem(way, 'arm_b', st))
        self.assertIsNone(BOXES.self_problem(way[::-1], 'arm_b', st))  # it may leave that pose again
        for arm, q in (('arm_a', QA), ('arm_b', QB), ('arm_b', home)):
            self.assertIsNone(BOXES.self_problem([q, q], arm, st))


class SeatMatch(unittest.TestCase):
    def test_quick_search_finds_the_same_seat(self):
        if importlib.util.find_spec('cv2') is None:
            self.skipTest('no OpenCV')
        import argparse
        import yaml
        import fixture_match as fm
        from cover_template import load_capture
        tpl = yaml.safe_load(open('calibration/cover_template.yaml'))
        args = dict(res=.5, step=4., shrink_mm=1.5, hole_weight=3., clip_mm=6., canny=[40, 120], engine_min_mm=30., table_z=.082,
                    rim_percentile=75., rim_mm=None, max_hole_res=2.)
        for name in ('engine_1218_044344', 'engine_1218_050306'):
            cap = load_capture(os.path.join('calibration/captures', name))
            a, b = (fm.match(*cap, tpl, argparse.Namespace(**args, full_search=full)) for full in (True, False))
            self.assertLess(np.abs(a['T_world'] - b['T_world']).max(), 1e-6, name)

    def test_depth_median(self):
        if importlib.util.find_spec('cv2') is None:
            self.skipTest('no OpenCV')
        import capture_view
        rng = np.random.default_rng(0)
        D = rng.normal(1., .1, (7, 230, 40)).astype(np.float32)
        D[rng.random(D.shape) < .4] = np.nan
        with np.errstate(all='ignore'):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                want = np.nanmedian(D, axis=0)
        self.assertTrue(np.array_equal(capture_view.depth_median(list(D)), want.astype(np.float32), equal_nan=True))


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
        ho.a = Obj(max_hand_tilt=10., max_wrist_tilt=8., max_disagree=.03, max_dz=.008, max_deep=.018)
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

    def test_depth_window(self):
        """Deep in the gripper is made up for by a higher release, a plate held only by its rim is not placed."""
        ho = H.Handover.__new__(H.Handover)
        ho.a = Obj(max_dz=.008, max_deep=.018)
        for dz, ok in ((-.011, True), (-.014, True), (.007, True), (-.020, False), (.010, False)):
            if ok:
                ho.check_hand({'dz_m': dz})
            else:
                with self.assertRaisesRegex(RuntimeError, 'not placing'):
                    ho.check_hand({'dz_m': dz})

    def test_refuses_bad_grips(self):
        ho = H.Handover.__new__(H.Handover)
        ho.a = Obj(max_hand_tilt=10., max_wrist_tilt=8., max_disagree=.03, max_dz=.008, max_deep=.018)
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
        for gate in (H.gate, M.FG.gate):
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
