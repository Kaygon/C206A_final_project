"""Tests with known answers. No ROS node, no robot, nothing moves.

Run from the repository root:
  python3 -m unittest planning_rrt.tests.test_known_answers -v

RrtTest and TimingTest need numpy only (a point moving in a square).
GeometryTest needs the team's motion_planning package.
CellTest uses the real URDF and needs PyKDL (source setup.bash first);
it is skipped with a message when PyKDL cannot be imported.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from planning_rrt import rrt, timing

LO, HI = np.zeros(2), np.ones(2)
START, GOAL = np.array([.1, .2]), np.array([.9, .2])


def square_world(gap):
    """In: None (no wall), 'closed' (full wall) or (y_low, y_high) of a
    hole in the wall at x = 0.45 .. 0.55. Out: is_free(q) for a point in
    the unit square."""
    def is_free(q):
        x, y = q
        if not (0 <= x <= 1 and 0 <= y <= 1):
            return False
        if gap is None or not .45 <= x <= .55:
            return True
        return gap != 'closed' and gap[0] <= y <= gap[1]
    return is_free


def dense_free(path, is_free, step=.001):
    """In: path, free test. Out: True if every point at a fine step along
    every segment is free (independent of rrt.edge_free)."""
    for a, b in zip(path[:-1], path[1:]):
        n = int(np.ceil(np.linalg.norm(b - a) / step)) + 1
        for u in np.linspace(0, 1, n + 1):
            if not is_free(a + u * (b - a)):
                return False
    return True


def quiet(*_):
    """Log function that prints nothing."""


class RrtTest(unittest.TestCase):
    def solve(self, gap, max_iter=2000):
        """Runs RRT-Connect in the square. Out: (path or None, is_free)."""
        is_free = square_world(gap)
        rng = np.random.default_rng(0)
        path = rrt.rrt_connect(START, GOAL, is_free, LO, HI, rng, step=.1,
                               edge_step=.01, max_iter=max_iter)
        return path, is_free

    def test_free_path_is_the_straight_line(self):
        path, _ = self.solve(None)
        self.assertEqual(len(path), 2)
        np.testing.assert_allclose(path[0], START)
        np.testing.assert_allclose(path[1], GOAL)

    def test_path_through_the_hole(self):
        path, is_free = self.solve((.75, .95))
        self.assertIsNotNone(path)
        np.testing.assert_allclose(path[0], START)
        np.testing.assert_allclose(path[-1], GOAL)
        self.assertTrue(dense_free(path, is_free))
        self.assertTrue(any(p[1] > .7 for p in path))
        short = rrt.shortcut(path, is_free, .01)
        self.assertLessEqual(len(short), len(path))
        np.testing.assert_allclose(short[0], START)
        np.testing.assert_allclose(short[-1], GOAL)
        self.assertTrue(dense_free(short, is_free))

    def test_blocked_path_gives_none(self):
        path, _ = self.solve('closed', max_iter=300)
        self.assertIsNone(path)

    def test_edge_through_wall_is_refused(self):
        is_free = square_world('closed')
        self.assertFalse(rrt.edge_free(START, GOAL, is_free, .01))
        self.assertTrue(rrt.edge_free(START, np.array([.4, .9]), is_free,
                                      .01))


class TimingTest(unittest.TestCase):
    def test_limits_and_endpoints(self):
        w = np.array([[0, 0, 0, 0, 0, 0], [.6, -.2, .1, 0, 0, 0],
                      [.6, .4, .1, .3, 0, -.5]], float)
        v, a = .15, .30
        d = timing.durations(w, v, a)
        t, q, seg = timing.sample(w, d)
        self.assertEqual(t[0], 0.)
        self.assertTrue(np.all(np.diff(t) > 0))
        self.assertAlmostEqual(t[-1], d.sum(), places=9)
        np.testing.assert_allclose(q[0], w[0])
        np.testing.assert_allclose(q[-1], w[-1])
        vel = np.diff(q, axis=0) / np.diff(t)[:, None]
        acc = np.diff(vel, axis=0) / ((t[2:] - t[:-2]) / 2)[:, None]
        self.assertLessEqual(np.abs(vel).max(), v)
        self.assertLessEqual(np.abs(acc).max(), a)
        curve = timing.Curve(w, d)
        np.testing.assert_allclose(curve(-1.), w[0])
        np.testing.assert_allclose(curve(d[0]), w[1], atol=1e-12)
        np.testing.assert_allclose(curve(1e9), w[2])
        # First segment: 0.6 rad at 0.15 rad/s peak -> 1.5 * 0.6 / 0.15 = 6 s,
        # times the 5 % spare.
        self.assertAlmostEqual(d[0], 6. * 1.05, places=9)


class GeometryTest(unittest.TestCase):
    def test_box_distance(self):
        try:
            from planning_rrt.scene import box_distance
        except ImportError as error:
            self.skipTest(f'cannot import the scene: {error}')
        half = np.array([.5, .5, .5])
        pts = np.array([[2., 0, 0], [0, 0, 0], [1.5, 1.5, 0], [0, .4, 0]])
        d = box_distance(pts, np.eye(4), half)
        np.testing.assert_allclose(d, [1.5, -.5, np.sqrt(2.), -.1],
                                   atol=1e-12)


class CellTest(unittest.TestCase):
    """Real URDF. Arm A is put at a made-up pose; arm B start and goal are
    drawn at random (fixed seed) until both are free and well apart."""

    @classmethod
    def setUpClass(cls):
        try:
            from planning_rrt import check_trajectory, planner, scene
            from motion_planning.robot_kinematics import RobotKinematics
        except ImportError as error:
            raise unittest.SkipTest(f'needs PyKDL and the team code: {error}')
        cls.planner, cls.scene, cls.check = planner, scene, check_trajectory
        state = {n: 0. for n in scene.required_joints()}
        arm_a = [.6, .4, 1.6, 0., 0., 0.]
        for i, value in enumerate(arm_a):
            state[f'{scene.PREFIX}arm_a_joint{i}'] = value
        state[scene.PREFIX + 'arm_a_gripper_width_joint'] = 1.
        state[scene.JAW] = 1.
        cls.model = RobotKinematics(str(scene.URDF), scene.BASE, scene.TIP)
        sc = scene.Scene(state, [])
        rng = np.random.default_rng(1)
        lo = np.maximum(cls.model.lower, -2.)
        hi = np.minimum(cls.model.upper, 2.)
        offset = np.array([.6, 0., 0., .3, .3, 0.])
        for _ in range(500):
            a = rng.uniform(lo, hi)
            b = a + offset
            # 5 mm more than the planner's margins. The cap of the upper
            # arm is always a few centimetres from the mount, so asking
            # for much more would leave no pose at all.
            if (np.any(b > hi) or sc.slack(a)[0] < .005
                    or sc.slack(b)[0] < .005):
                continue
            tip = sc.frames(b, 1.)['arm_b_tcp'][:3, 3]
            centres, _ = sc.spheres(sc.frames(a, 1.))
            if np.linalg.norm(centres - tip, axis=1).min() > .25:
                break
        else:
            raise unittest.SkipTest('found no free start and goal; run '
                                    'plan_cli --diagnose to see why')
        cls.state, cls.start, cls.goal = state, a, b
        cls.box = dict(name='test_box', type='box', frame='world',
                       xyz=tip.tolist(), rpy_deg=[0, 0, 0],
                       size=[.08, .08, .08])

    def plan(self, obstacles, **goal):
        """Plans from the class start with the given obstacles and goal."""
        return self.planner.plan(self.start, self.state, obstacles,
                                 log=quiet, **goal)

    def test_free_path(self):
        p = self.plan([], goal_joints=self.goal)
        np.testing.assert_allclose(p.q[0], self.start)
        np.testing.assert_allclose(p.q[-1], self.goal)
        self.assertTrue(np.all(np.diff(p.time) > 0))
        vel = np.diff(p.q, axis=0) / np.diff(p.time)[:, None]
        self.assertLessEqual(np.abs(vel).max(), p.limits.velocity)
        self.assertGreater(p.min_slack, 0.)
        curve, duration = p.curve()
        self.assertAlmostEqual(duration,
                               p.time[-1] / p.limits.speed_scale, places=6)
        np.testing.assert_allclose(curve(duration), self.goal)

    def test_goal_pose(self):
        target = self.model.fk(self.goal)
        p = self.plan([], goal_pose=target)
        self.assertLess(np.linalg.norm(p.tcp[-1][:3, 3] - target[:3, 3]),
                        .001)

    def test_goal_in_collision_is_refused(self):
        with self.assertRaises(self.planner.GoalInCollision):
            self.plan([self.box], goal_joints=self.goal)

    def test_start_in_collision_is_refused(self):
        sc = self.scene.Scene(self.state, [])
        tip = sc.frames(self.start, 1.)['arm_b_tcp'][:3, 3]
        box = dict(self.box, xyz=tip.tolist())
        with self.assertRaises(self.planner.StartInCollision):
            self.plan([box], goal_joints=self.goal)

    def test_goal_outside_limits_is_refused(self):
        bad = self.goal.copy()
        bad[1] = self.model.upper[1] + .1
        with self.assertRaises(self.planner.GoalInCollision):
            self.plan([], goal_joints=bad)

    def test_independent_check_agrees(self):
        p = self.plan([], goal_joints=self.goal)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'plan.npz'
            self.planner.save_plan(p, path)
            loaded, _ = self.planner.load_plan(path)
            np.testing.assert_allclose(loaded.q, p.q)
            good = self.check.check(path, current=p.state, obstacles=[],
                                    step=.01, log=quiet)
            bad = self.check.check(path, current=p.state,
                                   obstacles=[self.box], step=.01, log=quiet)
            moved = dict(p.state)
            moved[self.scene.ARM_JOINTS[0]] += .05
            away = self.check.check(path, current=moved, obstacles=[],
                                    step=.01, log=quiet)
        self.assertEqual(good['verdict'], 'PASS', good['rows'])
        self.assertGreaterEqual(good['env'][0], .01)
        self.assertEqual(bad['verdict'], 'FAIL')
        self.assertLess(bad['env'][0], .01)
        self.assertEqual(away['verdict'], 'FAIL')


if __name__ == '__main__':
    unittest.main()
