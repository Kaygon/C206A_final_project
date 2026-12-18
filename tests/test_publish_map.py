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
            depth = np.full((240, 320), .918, np.float32)
            bgr = np.full((*depth.shape, 3), 25, np.uint8)
            depth[70:106, 65:111] = .904
            bgr[70:106, 65:111] = 190
            depth[76:90, 75:85] = np.nan
            depth[110:200, 175:285] = .798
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
            with patch.object(scene, 'LATEST', str(folder / 'absent_scene_latest.yaml')):
                maps, overlay, optical = overview_maps(folder)
            self.assertEqual(set(maps), {'raw', 'table', 'foreground', 'clusters', 'objects'})
            self.assertEqual(optical, 'overview_optical')
            for xyz, rgb, frame in maps.values():
                self.assertEqual(frame, 'world')
                self.assertEqual(xyz.shape, rgb.shape)
                self.assertTrue(np.isfinite(xyz).all())
            self.assertGreater(len(maps['raw'][0]), len(maps['table'][0]))
            self.assertTrue(np.allclose(maps['table'][0][:, 2], .082, atol=.006))
            self.assertGreater(len(maps['foreground'][0]), 5000)
            colors = maps['objects'][1]
            self.assertTrue(np.any(np.all(colors == [0, 200, 0], axis=1)))
            self.assertTrue(np.any(np.all(colors == [255, 120, 0], axis=1)))
            # A cover pixel with absent depth is colored in RGB, not fabricated in 3D.
            self.assertGreater(int(overlay[80, 80, 1]), int(overlay[80, 80, 0]))
            self.assertEqual(before, {p.name: p.read_bytes() for p in folder.iterdir()})


if __name__ == '__main__':
    unittest.main()
