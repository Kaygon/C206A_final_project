"""Run from repository root: python3 -m unittest discover -s tests -p test_mask_outline.py
Synthetic D-shaped cover (98 x 74 mm) seen by the wrist camera, with a reflection hole in the depth near one
edge. Checks that the SAM3-outline points give the true centre and full outline where the depth points do not.
No ROS, no hardware.
"""
import sys
import unittest

import numpy as np

sys.path.insert(0, 'perception/grasp_oop_documented')
from mask_outline import mask_surface_points, optical_to_cloud  # noqa: E402
from grasp_pipeline import GraspPipeline  # noqa: E402

W, H, F = 960, 600, 520.0
P = np.array([[F, 0, W / 2, 0], [0, F, H / 2, 0], [0, 0, 1, 0]], float)


def inside_d(x, y):
    """D in plate mm: flat end at x = -49, round end (radius 37) centred at x = 12."""
    rect = (x >= -49) & (x <= 12) & (np.abs(y) <= 37)
    disc = (x > 12) & ((x - 12) ** 2 + y ** 2 <= 37 ** 2)
    return rect | disc


def area_centroid_mm():
    g = np.mgrid[-60:60:0.25, -45:45:0.25].reshape(2, -1)
    k = inside_d(*g)
    return g[:, k].mean(axis=1)


def scene(tilt_deg=8.0, dist=0.22, yaw_deg=25.0, glare=((25, 22, 18),), noise_mm=0.8, seed=1):
    """Plate frame in optical: origin `dist` ahead, x/y in plate, normal tilted. Returns mask, depth points
    (cloud frame) and the true centre (cloud frame)."""
    t, yw = np.radians(tilt_deg), np.radians(yaw_deg)
    Rz = np.array([[np.cos(yw), -np.sin(yw), 0], [np.sin(yw), np.cos(yw), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    R = Rx @ Rz                       # plate axes in optical; plate normal = -R[:,2] faces the camera
    o = np.array([0.01, -0.005, dist])
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    rays = np.dstack([(u - W / 2) / F, (v - H / 2) / F, np.ones_like(u, float)]).reshape(-1, 3)
    n = R[:, 2]
    s = (o @ n) / (rays @ n)
    X = rays * s[:, None]
    local = (X - o) @ R * 1000        # plate mm
    k = inside_d(local[:, 0], local[:, 1])
    mask = k.reshape(H, W).astype(np.uint8) * 255
    keep = k.copy()
    for gx, gy, r in glare:            # reflection: no depth there
        keep &= np.hypot(local[:, 0] - gx, local[:, 1] - gy) > r
    rng = np.random.default_rng(seed)
    X = X[keep]                        # stereo depth noise is along the pixel's ray
    pts = X * (1 + rng.normal(0, noise_mm / 1000, (len(X), 1)) / np.linalg.norm(X, axis=1, keepdims=True))
    c = o + R @ np.r_[area_centroid_mm(), 0] / 1000
    return mask, optical_to_cloud(pts), optical_to_cloud(c[None])[0]


class MaskOutlineTest(unittest.TestCase):
    def test_glare_hole_does_not_move_the_centre(self):
        mask, depth, truth = scene()
        pts, px, info = mask_surface_points(mask, P, depth, step=2)
        raw_err = np.linalg.norm(depth.mean(axis=0)[1:] - truth[1:]) * 1000      # across the view
        new_err = np.linalg.norm(pts.mean(axis=0)[1:] - truth[1:]) * 1000
        print(f'\n  centre error: depth points {raw_err:.1f} mm, SAM3 outline {new_err:.1f} mm '
              f'(depth on {info["depth_coverage"]:.0%} of the mask)')
        self.assertGreater(raw_err, 2.0)
        self.assertLess(new_err, 0.6)
        self.assertEqual(len(px), len(pts))

    def test_grasp_centre_and_size(self):
        mask, depth, truth = scene(glare=((30, 30, 14), (-40, -28, 12)))  # holes ON the outline
        pts, _, _ = mask_surface_points(mask, P, depth, step=2)
        old = GraspPipeline().run(depth)
        new = GraspPipeline().run(pts)
        size = np.sort(new.boundary.pca.dimensions_mm[:2])[::-1]
        size_old = np.sort(old.boundary.pca.dimensions_mm[:2])[::-1]
        g_old = np.linalg.norm(old.best.T_camera_grasp[1:3, 3] - truth[1:]) * 1000
        g_new = np.linalg.norm(new.best.T_camera_grasp[1:3, 3] - truth[1:]) * 1000
        print(f'\n  footprint: depth {size_old.round(1)} mm, outline {size.round(1)} mm (true 98 x 74)')
        print(f'  best grasp centre from the true centre: depth {g_old:.1f} mm, outline {g_new:.1f} mm')
        self.assertLess(np.max(np.abs(size - [98, 74])), 2.5)
        self.assertLess(g_new, g_old + 0.5)

    def test_no_glare_changes_little(self):
        mask, depth, truth = scene(glare=())
        pts, _, info = mask_surface_points(mask, P, depth, step=2)
        self.assertLess(np.linalg.norm(pts.mean(axis=0) - depth.mean(axis=0)) * 1000, 1.0)

    def test_falls_back_when_plane_untrustworthy(self):
        mask, depth, _ = scene()
        rng = np.random.default_rng(0)
        junk = depth[:40] + rng.normal(0, .05, (40, 3))
        with self.assertRaises(ValueError):
            mask_surface_points(mask, P, junk)


if __name__ == '__main__':
    unittest.main()
