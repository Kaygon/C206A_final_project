"""Replay the reported HOME and cover with URDF FK, without ROS or controllers.

This tests wrist geometry only. The Jetson still needs to check actual TF,
the frame and arm boxes, the engine zone, paired timing and the A return.
"""
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from tasks import table_scan as scan


HOME = np.radians([-32.4, 12.2, -111.9, -31., 67.1, -23.6])
COVER = np.array([1.0343, .5293, .096])


def chain(joints, tip):
    """Read a fixed/revolute URDF path from world and cache the fixed transforms."""
    path = []
    while tip != 'world':
        joint = joints[tip]
        path.append(joint)
        tip = joint.find('parent').get('link')
    transforms, axes, limits = [], [], []
    fixed = np.eye(4)
    for joint in reversed(path):
        origin = joint.find('origin')
        if origin is not None:
            local = np.eye(4)
            local[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
            rpy = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')
            local[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
            fixed = fixed @ local
        if joint.get('type') != 'fixed':
            assert joint.get('type') == 'revolute'
            axes.append(np.fromstring(joint.find('axis').get('xyz'), sep=' '))
            limits.append([float(joint.find('limit').get(k)) for k in ('lower', 'upper')])
            transforms.append(fixed)
            fixed = np.eye(4)

    def fk(q):
        pose = np.eye(4)
        if axes:
            rotations = Rotation.from_rotvec(np.asarray(axes) * q[:, None]).as_matrix()
            for frame, rotation in zip(transforms, rotations):
                pose = pose @ frame
                pose[:3, :3] = pose[:3, :3] @ rotation
        return pose @ fixed

    return fk, np.asarray(limits).T


def stage_curve(traj, stage, speed):
    duration = traj.time[-1] / speed
    return lambda t: traj.q[round(t / duration * (len(traj.q) - 1))], duration


class WristReplay(unittest.TestCase):
    def test_home_cover_and_survey_heights(self):
        path = Path(__file__).resolve().parents[1] / 'urdf' / 'cell_robotiq.urdf'
        joints = {j.find('child').get('link'): j for j in ET.parse(path).findall('joint')}
        tcp, (lower, upper) = chain(joints, 'arm_b_tcp')
        camera, _ = chain(joints, 'arm_b_wrist_camera_left_camera_frame_optical')
        base, _ = chain(joints, 'arm_b_base')
        world_base = base(HOME)
        base_world = np.linalg.inv(world_base)

        def trajectory(start, goal):
            u = np.linspace(0., 1., 101)
            q = start + (3*u**2 - 2*u**3)[:, None] * (goal - start)
            return Obj(q=q, time=u, tcp=base_world @ np.array([tcp(p) for p in q]))

        ho = Mock(T_wb=world_base, T_c_tcp=np.linalg.inv(camera(HOME)) @ tcp(HOME),
                  tcp_world=tcp, model=Obj(lower=lower, upper=upper),
                  planner=Obj(plan_joint_trajectory=trajectory))
        ho.a = Obj(max_look_travel_deg=70., max_look_base_deg=45., max_travel_deg=120.,
                   table_z=.082, max_wrist_z=.920, frame_margin=.030, velocity=.25)
        ho.state.return_value = {}
        ho.b_in_zone.return_value = False
        ho.boxes.path_problem.return_value = ho.boxes.ceiling_problem.return_value = None
        ho.wrist_top = lambda T: max(T[2, 3], T[2, 3] - .35 * T[2, 2])
        with patch.dict(sys.modules, {'tasks.full_place': Obj(PREFIX='', stage_curve=stage_curve)}):
            views = scan.plan_sweep(ho, COVER[:2], HOME.copy(), lambda _: np.zeros(6), 4.9, sweep_when_seen=True)

        # The old planner skipped the cover and pointed 37 degrees away at the first corner.
        first, duration = views[0]
        cam = camera(first(duration))
        ray = COVER - cam[:3, 3]
        self.assertGreaterEqual(cam[:3, 2] @ ray / np.linalg.norm(ray), np.cos(np.radians(5.)))
        # The opposite side becomes visible after re-centring the wrist.
        self.assertGreaterEqual(len(views), 4)
        last, duration = views[-1]
        np.testing.assert_allclose(last(0.), HOME)
        cam = camera(last(duration))
        ray = np.array([.3, 1.55, .096]) - cam[:3, 3]
        self.assertGreaterEqual(cam[:3, 2] @ ray / np.linalg.norm(ray), np.cos(np.radians(18.)))
        previous = HOME
        for curve, duration in views:
            start, goal = curve(0.), curve(duration)
            np.testing.assert_allclose(start, previous)
            previous = goal
            np.testing.assert_allclose(goal[:3], HOME[:3])
            self.assertLessEqual(np.max(np.abs(goal - start)), np.radians(70.) + 1e-8)
            self.assertLessEqual(np.max(np.abs(goal - HOME)), np.radians(70.) + 1e-8)
            self.assertTrue(np.all((lower <= goal) & (goal <= upper)))
            # Oversample independently of the path supplied to check_view.
            heights = [ho.wrist_top(tcp(q)) for q in np.linspace(start, goal, 501)]
            self.assertLess(max(heights), .920)
