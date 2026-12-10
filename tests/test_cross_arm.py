"""Offline checks. Run python3 tests/test_cross_arm.py at the project root."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import json
import subprocess

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration import cross_arm as ca
from tasks import seat_job


class TestAlignment(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = self.root / 'model.json'
        u = np.deg2rad(1.)
        self.R = np.array([[np.cos(u), -np.sin(u)], [np.sin(u), np.cos(u)]])
        self.c = np.array([1000., 1250.])
        self.delta = np.array([15., -16.])
        self.data = dict(format=ca.FORMAT, train=[], test=[])
        for i, xy in enumerate([(-60,-60), (60,-60), (0,60), (-25,0), (25,0)]):
            pair = {'id': str(i)}
            for side in 'ab':
                T = np.eye(4)
                a = np.deg2rad(179 + 13*i + (side=='b'))
                T[:2,:2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
                T[:2,3] = (self.c + (xy if side=='a' else self.R @ xy + self.delta))/1000
                pair[side] = ca.observation({'camera':ca.CAM[side]}, T, .7, side, str(i)+side)
            self.data['train' if i < 3 else 'test'].append(pair)
        self.path.write_text(json.dumps(self.data))
        self.T = np.eye(4)
        self.T[:3,3] = [1.,1.25,.1857]

    def test_world_transform(self):
        out, details = ca.apply_file(self.path, {'camera':ca.CAM['a']}, self.T, .7, 'fresh')
        np.testing.assert_allclose(out[:2,3]*1000, self.c+self.delta)
        np.testing.assert_allclose(out[:2,:2], self.R)
        np.testing.assert_array_equal(out[2], self.T[2])
        self.assertEqual(details['raw_arm_a']['xy'], self.c.tolist())

    def test_holdout_never_trains(self):
        before = ca.fit(self.data)[0:2]
        self.data['test'][0]['b']['xy'][0] += 1
        for x,y in zip(before, ca.fit(self.data)[:2]):
            np.testing.assert_allclose(x,y)
        self.data['test'][0]['b']['xy'][0] += 6
        with self.assertRaises(ValueError):
            ca.fit(self.data)

    def test_invalid_inputs(self):
        for camera, score in [('b',.7), ('a',4.73), ('a',np.nan)]:
            with self.assertRaises(ValueError):
                ca.apply_file(self.path, {'camera':ca.CAM[camera]}, self.T, score, 'bad')
        self.T[0,3] += .25
        with self.assertRaises(ValueError):
            ca.apply_file(self.path, {'camera':ca.CAM['a']}, self.T, .7, 'far')

    def test_wrong_orientation(self):
        self.data['test'][0]['a']['yaw'] += 180
        with self.assertRaises(ValueError):
            ca.fit(self.data)

    def test_degenerate(self):
        for p in self.data['train']:
            p['a']['xy'][0] = 1000
        with self.assertRaises(ValueError):
            ca.fit(self.data)

    def test_duplicate(self):
        self.data['test'][0] = self.data['train'][0]
        with self.assertRaises(ValueError):
            ca.fit(self.data)

    def test_seat_job(self):
        cal, result = self.root/'cal.yaml', self.root/'result.yaml'
        cal.write_text('previous')
        for camera, enabled, report, ok in [('a',False,False,True),('b',True,False,True),
                                              ('a',True,True,True),('a',True,False,False)]:
            def run(cmd, **kw):
                if 'calibration/capture_view.py' in cmd:
                    return subprocess.CompletedProcess(cmd,0,'saved /tmp/example','')
                self.assertEqual('--cross-arm' in cmd, enabled and camera=='a')
                cal.write_text('changed')
                line = 'Cross-arm A->B: world delta +15 -16 mm' if report else ''
                return subprocess.CompletedProcess(cmd,0,'match: mean edge distance 0.70 mm\n'+line,'')
            cal.write_text('previous')
            env = {'C106A_SEAT_ALIGNMENT':str(self.path)} if enabled else {}
            with patch.dict('os.environ',env,clear=True), patch.object(seat_job,'CAL',str(cal)), \
                 patch.object(sys,'argv',['seat_job','--out',str(result),'--camera',ca.CAM[camera]]), \
                 patch.object(subprocess,'run',run):
                seat_job.main()
            self.assertEqual(yaml.safe_load(result.read_text())['ok'],ok)
            self.assertEqual(cal.read_text(),'changed' if ok else 'previous')


if __name__ == '__main__':
    unittest.main()
