"""Offline tests of the live SAM3 grasp planner's polygon-area centrality."""
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

# The live grasp modules use sibling imports, matching their CLI entry point.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] /
                       'perception' / 'grasp_oop_documented'))
from generate_pca import PCAAnalyzer
from grasp_boundary import BoundaryExtractor, BoundaryResult
from grasp_candidates import GraspPlanner


class GraspAreaCentroidTests(unittest.TestCase):
    def setUp(self):
        x, y = np.meshgrid(np.linspace(-50, 50, 21),
                           np.linspace(-25, 25, 11))
        self.points = np.column_stack([x.ravel(), y.ravel(),
                                       np.full(x.size, 500.)]) / 1000
        self.boundary = self.fit(self.points)

    @staticmethod
    def fit(points):
        return BoundaryExtractor().extract(PCAAnalyzer().fit(points))

    def test_polygon_area_not_vertex_mean(self):
        hull = np.array([[0., 0.], [60., 0.], [40., 40.], [0., 40.]])
        reference = np.array([25.333333333333, 18.666666666667])
        boundary = replace(self.boundary, hull_mm=hull)
        np.testing.assert_allclose(boundary.area_centroid_mm, reference)
        self.assertFalse(np.allclose(hull.mean(axis=0), reference))
        # Extra collinear vertices, reversal, and translation must not bias
        # the filled area centroid.
        refined = np.insert(hull, 1, [30., 0.], axis=0)[::-1]
        shift = np.array([150., -80.])
        np.testing.assert_allclose(
            replace(boundary, hull_mm=refined + shift).area_centroid_mm,
            reference + shift)

    def test_degenerate_hull_rejected(self):
        boundary = replace(self.boundary,
                           hull_mm=np.array([[0., 0.], [1., 1.], [2., 2.]]))
        with self.assertRaises(ValueError):
            GraspPlanner().plan(boundary)

    def test_grasp_center_independent_of_interior_point_density(self):
        # Overweight one interior band without changing the physical outline.
        band = self.points[np.isclose(self.points[:, 0], -.035)]
        biased_points = np.vstack([self.points, np.tile(band, (50, 1))])
        biased = self.fit(biased_points)
        self.assertGreater(abs(biased.pca.centroid[0]), .020)
        planner = GraspPlanner(sample_interval_mm=2.)
        for b in (self.boundary, biased):
            c = b.area_centroid_mm
            area_camera = b.pca.to_camera([*c, b.plane_center_mm])
            np.testing.assert_allclose(area_camera, [0., 0., .5], atol=1e-7)
            best = planner.plan(b).best
            # The score selects the central feasible grasp, while the grasp
            # translation still maps the actual contact midpoint via PCA.
            np.testing.assert_allclose(best.T_camera_grasp[:3, 3],
                                       [0., 0., .5], atol=.0011)
            np.testing.assert_allclose(
                best.T_camera_grasp[:3, 3],
                b.pca.to_camera([*best.center_mm, b.plane_center_mm]))
            delta = best.center_mm - c
            alignment = (-best.normals[0] @ best.direction
                         + best.normals[1] @ best.direction) / 2
            expected = (.55 * alignment
                        + .30 * np.exp(-(delta @ delta) /
                                       (2 * planner.center_sigma_mm**2))
                        + .15 * (1 - best.opening_mm / planner.max_width_mm))
            self.assertAlmostEqual(best.score, expected)

    def test_saved_diagnostic_centroid(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'boundary.npz'
            self.boundary.save(path)
            with np.load(path) as data:
                np.testing.assert_allclose(data['area_centroid_mm'],
                                           self.boundary.area_centroid_mm)
            np.testing.assert_allclose(BoundaryResult.load(path).area_centroid_mm,
                                       self.boundary.area_centroid_mm)


if __name__ == '__main__':
    unittest.main()
