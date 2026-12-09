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

    def test_fast_check_equals_first_method(self):
        """Corner hulls and several balls must give the same verdict and
        the same smallest distances (within 1 mm) as the first method.
        Values above 50 mm are only bounds in both, so they are cut."""
        p = self.plan([], goal_joints=self.goal)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'plan.npz'
            self.planner.save_plan(p, path)
            new, old = (self.check.check(path, current=p.state,
                                         obstacles=[], step=.01, log=quiet,
                                         fast=fast) for fast in (True, False))
        self.assertEqual(new['verdict'], old['verdict'])
        for key in ('env', 'own'):
            a, b = min(new[key][0], .05), min(old[key][0], .05)
            self.assertLessEqual(a, b + 1e-9, key)      # never looser
            self.assertLessEqual(b - a, .001, key)

    def cache_scene(self, folder=None, **options):
        """Out: Scene of the class state with its cache in `folder`."""
        return self.scene.Scene(self.state, [], cache_dir=folder, **options)

    def mount_configurations(self, count=50):
        """Out: `count` joint sets: half spread over the joint limits,
        half around a pose with the upper arm cap next to the mount."""
        rng = np.random.default_rng(5)
        lo, hi = self.model.lower, self.model.upper
        wide = rng.uniform(lo, hi, (count // 2, 6))
        near = np.radians([-40.9, -33.6, -88.9, -28.9, 68.4, -161.5])
        close = near + rng.uniform(-.3, .3, (count - count // 2, 6))
        return np.vstack([wide, np.clip(close, lo, hi)])

    def near_configurations(self, sc, fixed, per_side=15, grid_step=.1):
        """In: Scene, fixed link of a mesh pair. Scans joints 0 and 1 over
        their limits (only they move the upper arm), keeps the grid poses
        whose mesh distance is below CUT, then draws configurations
        around those poses with a fixed seed: up to per_side below the
        margin and per_side above it, topped up from either side.
        Out: (configurations, how many of them are below the margin,
        number of grid poses below CUT, smallest grid distance)."""
        upper = self.scene.UPPER
        lo, hi = self.model.lower, self.model.upper
        rng = np.random.default_rng(7)

        def distance(q):
            return sc.mesh_distance(upper, fixed, sc.frames(q, 1.))

        grid, smallest = [], np.inf
        for j0 in np.arange(lo[0], hi[0], grid_step):
            for j1 in np.arange(lo[1], hi[1], grid_step):
                q = (lo + hi) / 2
                q[:2] = j0, j1
                d = distance(q)
                smallest = min(smallest, d)
                if d < self.CUT:
                    grid.append((j0, j1))
        below, above = [], []
        for _ in range(400 if grid else 0):
            if len(below) >= 2 * per_side and len(above) >= 2 * per_side:
                break
            q = rng.uniform(lo, hi)
            centre = np.array(grid[rng.integers(len(grid))])
            q[:2] = np.clip(centre + rng.uniform(-.05, .05, 2),
                            lo[:2], hi[:2])
            d = distance(q)
            if d < self.CUT:
                (below if d <= sc.margin else above).append(q)
        take = below[:per_side] + above[:per_side]
        spare = below[per_side:] + above[per_side:]
        take += spare[:max(0, 2 * per_side - len(take))]
        count = sum(distance(q) <= sc.margin for q in take)
        return take, count, len(grid), smallest

    # Mesh distances are cut off near 51 mm. Below CUT a value is a real
    # measurement, so only such configurations can show a cache error.
    CUT = .045

    def test_cached_mesh_distance_is_safe(self):
        """Both cache levels, both mesh pairs, on configurations where the
        upper arm really is near the fixed part, on both sides of the
        margin: cached <= direct, and direct - cached is at most the
        stated loss. The field search must equal the plain search."""
        sc = self.cache_scene()
        upper, levels = self.scene.UPPER, range(len(sc.cache_steps))
        for _, fixed in sorted(sc.mesh_pairs):
            with self.subTest(pair=fixed):
                configs, below, poses, smallest = self.near_configurations(
                    sc, fixed)
                if not poses:
                    text = (f'{upper} / {fixed}: no pose on the joint 0 / '
                            f'joint 1 grid is closer than '
                            f'{self.CUT * 1000:.0f} mm (smallest '
                            f'{smallest * 1000:.0f} mm). The cache cannot '
                            f'change a verdict for this pair; nothing to '
                            f'compare.')
                    print('\n' + text)
                    self.skipTest(text)
                self.assertGreaterEqual(
                    len(configs), 20, f'{fixed}: too few close '
                    f'configurations ({poses} grid poses below the cut-off)')
                worst = [0. for _ in levels]
                for q in configs:
                    frames = sc.frames(q, 1.)
                    direct = sc.mesh_distance(upper, fixed, frames,
                                              field=False)
                    quick = sc.mesh_distance(upper, fixed, frames)
                    self.assertAlmostEqual(quick, direct, places=9)
                    self.assertLess(direct, self.CUT)
                    for level in levels:
                        cached = sc.cell_value(upper, fixed, q, level)
                        loss = sc.cache_loss(upper, level)
                        self.assertLessEqual(cached, direct + 1e-9,
                                             (fixed, level))
                        self.assertLessEqual(direct - cached, loss + 1e-6,
                                             (fixed, level))
                        worst[level] = max(worst[level], direct - cached)
                print(f'\n{upper} / {fixed}: {len(configs)} informative '
                      f'configurations per level ({below} at or below the '
                      f'{sc.margin * 1000:.0f} mm margin, '
                      f'{len(configs) - below} above), smallest grid '
                      f'distance {smallest * 1000:.0f} mm')
                for level in levels:
                    print(f'  level {level} (cell {sc.cache_steps[level]} '
                          f'rad): largest direct - cached '
                          f'{worst[level] * 1000:.2f} mm, stated loss '
                          f'{sc.cache_loss(upper, level) * 1000:.2f} mm')

    def test_cache_file_is_keyed(self):
        """A saved cache is reused by an equal scene and not by a scene
        with another parameter."""
        upper, fixed = self.scene.UPPER, 'mount_base_link'
        q = self.mount_configurations(4)[-1]
        with tempfile.TemporaryDirectory() as folder:
            first = self.cache_scene(folder)
            value = first.cell_value(upper, fixed, q, 1)
            first.save_cache()
            same = self.cache_scene(folder)
            self.assertEqual(same.cell_value(upper, fixed, q, 1), value)
            self.assertEqual(same.stats['hits'][1], 1)
            other = self.cache_scene(folder, cache_steps=(.02, .001))
            other.cell_value(upper, fixed, q, 1)
            self.assertEqual(other.stats['hits'][1], 0)


if __name__ == '__main__':
    unittest.main()
