"""Offline checks of the read-only map and overview visualization modes."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import yaml

from perception.publish_map import load_map, overview_maps, pack_cloud, scene_module


class PublishMapTests(unittest.TestCase):
    def test_legacy_saved_map(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / 'map.npz'
            xyz = np.array([[1., 2., 3.], [np.nan, 0., 0.]])
            rgb = np.array([[12, 34, 56], [0, 0, 0]])
            np.savez(p, xyz=xyz, rgb=rgb, map_frame='world')
            points, colors, frame = load_map(p)
            np.testing.assert_array_equal(points, xyz[:1])
            np.testing.assert_array_equal(colors, rgb[:1])
            self.assertEqual(frame, 'world')
            self.assertEqual(len(pack_cloud(points, colors)), 16)
            self.assertEqual(int(np.frombuffer(pack_cloud(points, colors), '<u4')[-1]), 0x0c2238)
            with self.assertRaises(ValueError):
                load_map(p, 'arm_b_base')

    def test_overview_snapshot_real_detection_helpers(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            # A calibrated overhead camera sees a black table, a thin bright
            # cover and a taller engine. Missing cover depth tests the overlay.
            # Overview depth reads the table 80 mm below the calibrated plane.
            depth = np.full((240, 320), .998, np.float32)
            bgr = np.full((*depth.shape, 3), 25, np.uint8)
            depth[70:106, 65:111] = .984
            bgr[70:106, 65:111] = 190
            depth[76:90, 75:85] = np.nan
            depth[110:200, 175:285] = .878
            bgr[110:200, 175:285] = 90
            K = [[400., 0., 160.], [0., 400., 120.], [0., 0., 1.]]
            T = [[1., 0., 0., .85], [0., -1., 0., .85],
                 [0., 0., -1., 1.], [0., 0., 0., 1.]]
            meta = {'K': K, 'T_world_optical': T, 'optical_frame': 'overview_optical'}
            (folder / 'meta.yaml').write_text(yaml.safe_dump(meta))
            np.save(folder / 'depth.npy', depth)
            cv2.imwrite(str(folder / 'rgb.png'), bgr)
            before = {p.name: p.read_bytes() for p in folder.iterdir()}
            scene = scene_module()
            # A historical scene must not be needed or written for replay.
            with patch.object(scene, 'LATEST', str(folder / 'absent_scene_latest.yaml')), \
                    patch.object(scene, 'table_plane', wraps=scene.table_plane) as fit:
                maps, overlays, optical = overview_maps(folder)
            # Only the original find_blobs and bright_cover calls fit a
            # plane; the visualizer does not add another fit.
            self.assertEqual(fit.call_count, 2)
            self.assertEqual(set(maps), {'raw', 'table', 'table_inliers', 'table_roi_inliers',
                                         'foreground', 'clusters', 'objects'})
            self.assertEqual(set(overlays), {'overlay', 'table_overlay',
                                            'foreground_overlay', 'clusters_overlay'})
            for image in overlays.values():
                self.assertEqual(image.shape, bgr.shape)
            self.assertEqual(optical, 'overview_optical')
            for xyz, rgb, frame in maps.values():
                self.assertEqual(frame, 'world')
                self.assertEqual(xyz.shape, rgb.shape)
                self.assertTrue(np.isfinite(xyz).all())
            self.assertGreater(len(maps['raw'][0]), len(maps['table'][0]))
            self.assertTrue(np.allclose(maps['table'][0][:, 2], .082, atol=.006))
            self.assertTrue(np.allclose(maps['table_inliers'][0][:, 2], .002, atol=.006))
            self.assertTrue(np.allclose(maps['table_roi_inliers'][0][:, 2], .002, atol=.006))
            self.assertGreater(len(maps['foreground'][0]), 5000)
            colors = maps['objects'][1]
            self.assertTrue(np.any(np.all(colors == [0, 200, 0], axis=1)))
            self.assertTrue(np.any(np.all(colors == [255, 120, 0], axis=1)))
            engine = maps['objects'][0][np.all(colors == [255, 120, 0], axis=1)]
            self.assertTrue(np.allclose(engine[:, 2], .202, atol=.006))
            # A cover pixel with absent depth is colored in RGB, not fabricated in 3D.
            self.assertGreater(int(overlays['overlay'][80, 80, 1]), int(overlays['overlay'][80, 80, 0]))
            self.assertEqual(before, {p.name: p.read_bytes() for p in folder.iterdir()})

    def test_display_crop_does_not_refit_original_plane(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            depth = np.full((200, 300), .995, np.float32)  # floor z=5 mm
            depth[70:130, 100:200] = .918  # actual table z=82 mm
            bgr = np.full((*depth.shape, 3), 20, np.uint8)
            K = [[400., 0., 150.], [0., 400., 100.], [0., 0., 1.]]
            T = [[1., 0., 0., .85], [0., -1., 0., .85],
                 [0., 0., -1., 1.], [0., 0., 0., 1.]]
            (folder / 'meta.yaml').write_text(yaml.safe_dump({
                'K': K, 'T_world_optical': T, 'optical_frame': 'overview_optical'}))
            np.save(folder / 'depth.npy', depth)
            cv2.imwrite(str(folder / 'rgb.png'), bgr)
            scene = scene_module()
            with patch.object(scene, 'LATEST', str(folder / 'absent.yaml')), \
                    patch.object(scene, 'table_plane', wraps=scene.table_plane) as fit:
                maps, _, _ = overview_maps(folder, table_area=(750, 950, 790, 910))
            # Original detector fits the plane for blobs, the engine
            # fallback and RGB cover selection, and nothing extra.
            self.assertEqual(fit.call_count, 3)
            self.assertGreater(len(maps['table_inliers'][0]), 30000)
            self.assertTrue(np.allclose(maps['table_inliers'][0][:, 2], .005, atol=.006))
            # The ROI contains the physical tabletop but not the original
            # floor fit. A faithful display must NOT invent new inliers.
            self.assertEqual(len(maps['table_roi_inliers'][0]), 0)
            self.assertEqual(len(maps['table'][0]), 0)


if __name__ == '__main__':
    unittest.main()
