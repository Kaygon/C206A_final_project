"""Offline motion and lock tests. No ROS controller imports or robot connection."""
import os
import sys
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from tasks import table_scan as scan
from tasks.table_lock import Fix, acquire, overview_xy


class Acquisition(unittest.TestCase):
    def setUp(self):
        self.xy = np.array([1., .75])
        self.axis = np.array([1., 0.])
        self.previous = Fix(1., self.xy, self.axis)
        self.obs = Obj(axis=self.axis, reason='invalid')

    def replay(self, frames, previous=None, strict=False, now=13.):
        self.obs.read = Mock(side_effect=frames)
        with patch('tasks.table_lock.now', side_effect=[10.] + [now]*len(frames)), \
                patch('tasks.table_lock.time.monotonic', side_effect=[0.]*(len(frames)+1) + [100.]):
            return acquire(self.obs, None, lambda _: None, self.xy, previous, strict=strict)

    def test_only_distinct_fresh_stable_views_count(self):
        sample = (12., self.xy)
        for seq in [[sample, sample], [(9., self.xy), sample],
                    [sample, (15., self.xy)], [sample, None, (12.9, self.xy)],
                    [sample, (12.8, self.xy + .03)], [(12., self.xy + .1), (12.9, self.xy + .1)]]:
            with self.subTest(seq=seq):
                self.assertIsNone(self.replay(seq))
        # 10.5 is after the check start but 4.5 s old when read: too old
        self.assertIsNone(self.replay([(10.5, self.xy), (11.5, self.xy)], now=15.))
        # 2.3 s pipeline delay (measured on the Jetson) still locks
        self.assertIsNotNone(self.replay([(10.5, self.xy), (11.5, self.xy)], now=12.8))
        lock = self.replay([sample, sample, (12.8, self.xy + [.004, 0])])
        np.testing.assert_allclose(lock.xy, self.xy + [.002, 0])

    def test_small_correction_during_approach_but_not_frozen_pick(self):
        seq = [(t, self.xy + [.012, 0]) for t in (11.5, 12.5)]
        self.assertIsNotNone(self.replay(seq, self.previous))
        with self.assertRaises(RuntimeError):
            self.replay(seq, self.previous, strict=True)
        with self.assertRaises(RuntimeError):
            self.replay([None], self.previous)
        self.obs.axis = -self.axis
        with self.assertRaises(RuntimeError):
            self.replay(seq, self.previous)

    def test_overview(self):
        self.assertIsNone(overview_xy(None))
        self.assertIsNone(overview_xy({'height_mm': 120}))
        np.testing.assert_allclose(overview_xy({'height_mm': 14, 'xy_mm': [1000, 750]}), self.xy)
        with self.assertRaises(RuntimeError):
            overview_xy({'height_mm': 14, 'xy_mm': [np.nan, 750]})


class Motion(unittest.TestCase):
    def test_excludes_base_corner_and_prioritizes_hint(self):
        points = scan.corners([.2025, .587], [1.4, 1.45])
        self.assertEqual(len(points), 3)
        np.testing.assert_allclose(points[0], [1.5, 1.55])
        self.assertFalse(any(np.allclose(p, [.30, .15]) for p in points))

    def test_optical_axis_and_wrist_limits(self):
        def camera(q):
            T = np.eye(4)
            T[:3, :3] = Rotation.from_euler('xyz', q[3:]).as_matrix() @ np.diag([1., -1., -1.])
            T[:3, 3] = [.9, .85, .75]
            return T

        q = np.array([.1, .2, .3, 0., 0., 0.])
        model = Obj(lower=np.full(6, -2.), upper=np.full(6, 2.))
        target = np.array([1.5, 1.55, .096])
        dest = scan.aim(camera, target, q, q, model, 1.2)
        np.testing.assert_array_equal(dest[:3], q[:3])
        self.assertLessEqual(np.max(np.abs(dest - q)), 1.2)
        self.assertGreater(camera(dest)[:3, 2] @ scan.direction(camera(dest), target), .99)
        with self.assertRaises(ValueError):
            scan.aim(camera, target, q, q, model, .01)

    def test_dual_controller_stops_do_not_authorize_match(self):
        for stop in (False, True):
            r, w = os.pipe()
            with os.fdopen(r, 'rb') as reader:
                ho = Mock(seat_job=Obj(stdin=os.fdopen(w, 'wb')))

                def pair(*args, on_a_done, **kw):
                    on_a_done()
                    if stop:
                        raise RuntimeError('controller abort')

                ho.pair_curves.side_effect = pair
                if stop:
                    with self.assertRaises(RuntimeError):
                        scan.start_scan(ho, None, (None, 2.), None, 1.)
                else:
                    scan.start_scan(ho, None, (None, 2.), None, 1.)
                self.assertEqual(reader.read(), b'C' if stop else b'CM')

    def test_failed_match_even_on_zero_exit(self):
        ho = Mock()
        ho.seat_job.poll.return_value = 0
        ho.seat_job_state.return_value = dict(ok=False, captured=True)
        with self.assertRaises(RuntimeError):
            scan.check_seat(ho)

    def test_preview_and_search_failure_cannot_start_approach(self):
        modules = {'tasks.full_place': Obj(gate=Mock()), 'tasks.pick_and_place': Obj(SCENE=None),
                   'yaml': Obj()}
        ho = Mock()
        ho.plan_a_to_seat.return_value = (Mock(), 2.)
        ho.seat_job.poll.return_value = None
        with patch.dict(sys.modules, modules), patch.object(scan, 'require_home'), \
                patch.object(scan, 'plan_sweep', return_value=[(Mock(), 3.)]), \
                patch.object(scan, 'start_scan') as start, patch.object(scan, 'survey', return_value=None), \
                patch.object(scan, 'TableObserver') as observer, patch.object(scan, 'acquire', return_value=None):
            observer.return_value.read.return_value = None
            ho.a.execute = False
            self.assertIsNone(scan.scan(ho, None, None, Mock()))
            start.assert_not_called()
            modules['tasks.full_place'].gate.assert_not_called()
            ho.a.execute = True
            with self.assertRaisesRegex(RuntimeError, 'No table cover'):
                scan.scan(ho, None, None, Mock())
            ho.move_traj.assert_not_called()
            ho.a_park.assert_not_called()
            ho.seat_job.wait.assert_called_once()
            observer.return_value.close.assert_called_once()

    def test_overview_focus_then_three_views_and_only_first_is_paired(self):
        ho = Mock(T_wb=np.eye(4), T_c_tcp=np.eye(4))
        ho.tcp_world.return_value = np.eye(4)
        ho.state.return_value = {}
        ho.a = Obj(max_look_travel_deg=70., max_travel_deg=120., table_z=.082, velocity=.25)
        ho.planner.plan_joint_trajectory.return_value = Obj(time=[0., 2.])
        def stage(traj, idx, scale):
            return Mock(), traj.time[-1] / scale
        modules = {'tasks.full_place': Obj(PREFIX='', stage_curve=stage)}
        hint = np.array([.85, .70])
        with patch.dict(sys.modules, modules), patch.object(scan, 'check_view', return_value=.81), \
                patch.object(scan, 'aim', return_value=np.zeros(6)) as aim:
            views = scan.plan_sweep(ho, hint, np.zeros(6), lambda t: np.zeros(6), 6., sweep_when_seen=True)
        self.assertEqual(len(views), 4)
        np.testing.assert_allclose(aim.call_args_list[0].args[1][:2], hint)
        self.assertGreaterEqual(views[0][1], 10.)
        ho.pair_curves.assert_called_once()
        self.assertTrue(ho.pair_curves.call_args.kwargs['plan_only'])
        self.assertEqual(ho.check_camera_return.call_count, 3)

    def test_overview_cover_gives_one_direct_view(self):
        ho = Mock(T_wb=np.eye(4), T_c_tcp=np.eye(4))
        ho.tcp_world.return_value = np.eye(4)
        ho.state.return_value = {}
        ho.a = Obj(max_look_travel_deg=70., max_travel_deg=120., table_z=.082, velocity=.25)
        ho.planner.plan_joint_trajectory.return_value = Obj(time=[0., 2.])
        modules = {'tasks.full_place': Obj(PREFIX='', stage_curve=lambda traj, i, sc: (Mock(), traj.time[-1] / sc))}
        hint = np.array([.85, .70])
        with patch.dict(sys.modules, modules), patch.object(scan, 'check_view', return_value=.81), \
                patch.object(scan, 'aim', return_value=np.zeros(6)) as aim:
            views = scan.plan_sweep(ho, hint, np.zeros(6), lambda t: np.zeros(6), 6.)
        self.assertEqual(len(views), 1)
        self.assertEqual(aim.call_count, 1)
        np.testing.assert_allclose(aim.call_args.args[1][:2], hint)

    def test_wrist_retries_planning_only(self):
        ho = Mock()
        args = (ho, lambda q: np.eye(4), np.array([1., 1., 0.]), np.zeros(6), np.zeros(6), 1., {})
        with patch.object(scan, 'aim', return_value=np.zeros(6)) as aim, \
                patch.object(scan, 'check_view', side_effect=[ValueError('frame'), ValueError('gap'), .91]):
            self.assertEqual(scan.wrist_view(*args)[-1], 3)
            self.assertEqual([c.kwargs['roll_deg'] for c in aim.call_args_list], [0., 25., -25.])
        with patch.object(scan, 'aim', return_value=np.zeros(6)), \
                patch.object(scan, 'check_view', side_effect=RuntimeError('stale feedback')) as check:
            with self.assertRaisesRegex(RuntimeError, 'stale feedback'):
                scan.wrist_view(*args)
            check.assert_called_once()

    def test_path_guards(self):
        ho = Mock(T_wb=np.eye(4), T_c_tcp=np.eye(4))
        ho.a = Obj(max_travel_deg=120, max_look_travel_deg=70, max_look_base_deg=45,
                   table_z=.082, max_wrist_z=.85, frame_margin=.03)
        ho.wrist_top.return_value = .7
        ho.b_in_zone.return_value = False
        ho.boxes.path_problem.return_value = ho.boxes.ceiling_problem.return_value = None
        poses = np.repeat(np.eye(4)[None], 3, axis=0)
        poses[:, 2, 3] = .42
        trajectory = Obj(q=np.zeros((3, 6)), tcp=poses)
        with patch.dict(sys.modules, {'tasks.full_place': Obj(PREFIX='')}):
            scan.check_view(ho, trajectory, {})
            # The interior peak matters even if both endpoints are low.
            for ceiling, peak in ((.95, .921), (.92, .920), (.85, .851), (.92, np.nan)):
                ho.a.max_wrist_z = ceiling
                ho.wrist_top.side_effect = [.72, peak, .73]
                with self.assertRaisesRegex(ValueError, 'height limit'):
                    scan.check_view(ho, trajectory, {})
            ho.wrist_top.side_effect = None
            with self.assertRaisesRegex(ValueError, 'loss'):
                scan.check_view(ho, trajectory, {}, np.array([0., 0., .096]))
            for fn, bad in ((ho.boxes.path_problem, 'gap'), (ho.boxes.ceiling_problem, 'frame'),
                            (ho.wrist_top, 1.), (ho.b_in_zone, True)):
                original, fn.return_value = fn.return_value, bad
                with self.assertRaises(ValueError):
                    scan.check_view(ho, trajectory, {})
                fn.return_value = original
            poses[1, 2, 3] = .20
            with self.assertRaisesRegex(ValueError, 'dips'):
                scan.check_view(ho, trajectory, {})

    def test_approach_centres_each_step_on_latest_position(self):
        ho = Mock(T_c_tcp=np.eye(4))
        ho.a.cover_view_h = .25
        cam = np.diag([1., -1., -1., 1.])
        cam[:3, 3] = [.6, .8, .7]
        ho.tcp_world.side_effect = lambda q: cam
        ho.ik_world.return_value = np.zeros(6)
        with patch.object(scan, 'check_view') as guard:
            for x in (.90, .91, .91, .91, .91, .91):
                target = np.array([x, .8, .096])
                traj = scan.approach_step(ho, target, np.zeros(6), {})
                if traj is None:
                    break
                goal = ho.ik_world.call_args.args[0]
                self.assertLessEqual(np.linalg.norm(goal[:3, 3] - cam[:3, 3]), .140001)
                np.testing.assert_allclose(goal[:3, 2], scan.direction(goal, target))
                np.testing.assert_allclose(guard.call_args.args[-1], target)
                cam = goal
            self.assertIsNone(traj)
            np.testing.assert_allclose(cam[:3, 3], [.91, .8, .346])

    def test_second_overview_required_before_approach(self):
        cover = dict(height_mm=14., xy_mm=[800., 750.])
        state = {'engine': {'xy_mm': [1000., 1220.]}}
        modules = {'tasks.full_place': Obj(gate=Mock()), 'tasks.pick_and_place': Obj(SCENE=Mock()),
                   'yaml': Obj(safe_load=lambda text: state)}
        ho = Mock(seat_xy=np.array([1., 1.22]))
        ho.a.execute, ho.a.table_z, ho.a.velocity = True, .082, .25
        ho.plan_a_to_seat.return_value = (Mock(), 2.)
        ho.seat_job.poll.return_value = 0
        ho.seat_job_state.return_value = dict(ok=True, captured=True)
        ho.c.snapshot.return_value = (np.zeros(6), 1.)
        fix = Fix(12., np.array([.8, .75]), np.array([0., 1.]))
        with patch.dict(sys.modules, modules), patch.object(scan, 'require_home'), \
                patch.object(scan, 'plan_sweep', return_value=[(Mock(), 3.)]), \
                patch.object(scan, 'start_scan'), patch.object(scan, 'survey', return_value=None), \
                patch.object(scan, 'TableObserver') as observer, patch.object(scan, 'acquire', return_value=fix), \
                patch.object(scan, 'approach_step', side_effect=[Mock(), None]) as plan:
            observer.return_value.read.return_value = None
            with self.assertRaisesRegex(RuntimeError, 'Overview did not confirm'):
                scan.scan(ho, None, None, Mock())
            plan.assert_not_called()
            ho.move_traj.assert_not_called()
            state['cover'] = cover
            ho.move_traj.side_effect = lambda traj, scale, before_move: before_move()
            self.assertIs(scan.scan(ho, None, None, Mock()), fix)
            self.assertEqual(plan.call_count, 2)
            ho.move_traj.assert_called_once()
