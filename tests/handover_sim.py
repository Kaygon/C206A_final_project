"""Offline rehearsal of tasks.handover: its real main() with the real kinematics, planner, collision boxes, seat and place
planner code. Simulated: time, the two arms (they do what they are told), the person's hand, the tracker's noise and arm A's
camera cloud. No ROS, no robot. The noise and the hand's sway are assumptions, not measurements.

  python3 tests/handover_sim.py            # one run, printed like in the terminal
  python3 tests/handover_sim.py 40         # 40 random ways to hold the plate (about 3 s each)
"""
import collections
import contextlib
import json
import os
import re
import sys
import tempfile
import time as real_time
import types
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
os.chdir(ROOT)
sys.path[:0] = [ROOT, os.path.join(ROOT, 'calibration')]
from perception import jaw_centre, plate_geometry as pg  # noqa: E402

STUBS = ('rclpy rclpy.duration rclpy.parameter rclpy.node rclpy.qos rclpy.signals rclpy.time geometry_msgs geometry_msgs.msg '
         'sensor_msgs sensor_msgs.msg std_msgs std_msgs.msg visualization_msgs visualization_msgs.msg tf2_ros PyKDL '
         'tf2_msgs tf2_msgs.msg builtin_interfaces builtin_interfaces.msg cv2').split()


def load():
    """The programs under test, with ROS stubbed only while they are imported (on the Jetson nothing is missing)."""
    missing = {}
    for name in STUBS:
        try:
            __import__(name)
        except ImportError:
            m = types.ModuleType(name)
            m.__path__ = []
            m.__getattr__ = lambda n: type(n, (), {'__init__': lambda self, *a, **k: None})
            missing[name] = m
    with patch.dict(sys.modules, missing) if missing else contextlib.nullcontext():
        import place_planner
        from control import follow_controller, two_arms
        from motion_planning import robot_kinematics, trajectory_planner
        __import__('perception.plate_tracker')  # handover imports it later on
        from tasks import full_grasp, hand_take, handover
        ours = {k: m for k, m in sys.modules.items() if k.split('.')[0] in ('control', 'motion_planning', 'perception', 'tasks')}
    sys.modules.update(ours)
    return Obj(H=handover, HT=hand_take, FC=follow_controller, TP=trajectory_planner, PP=place_planner, FG=full_grasp,
               ArmBoxes=two_arms.ArmBoxes, RobotKinematics=None if 'PyKDL' in missing else robot_kinematics.RobotKinematics)


M = load()
H, PP = M.H, M.PP
_, POLY, _ = pg.plate_model(3.0)
FACE = (lambda m: m[m[:, 2] == 0])(pg.plate_model(2.0)[0])
P = H.PREFIX


class Arm:
    """The arm's kinematics from the URDF in numpy (for computers without PyKDL; same interface as RobotKinematics)."""

    def __init__(self, urdf, base, tip):
        J = {j.find('child').get('link'): j for j in ET.parse(urdf).getroot().findall('joint')}
        chain, link = [], tip
        while link in J:
            j = J[link]
            o, T = j.find('origin'), np.eye(4)
            if o is not None:
                T[:3, 3] = [float(v) for v in o.get('xyz', '0 0 0').split()]
                T[:3, :3] = Rotation.from_euler('xyz', [float(v) for v in o.get('rpy', '0 0 0').split()]).as_matrix()
            chain.append((T, j))
            link = j.find('parent').get('link')
        self.seg, self.names, lo, hi, A = [], [], [], [], np.linalg.inv(tf('world', base))
        for T, j in chain[::-1]:
            A = A @ T
            if j.get('type') != 'fixed':
                a = np.array([float(v) for v in j.find('axis').get('xyz').split()])
                K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
                self.seg.append((A, a, K, K @ K))
                self.names.append(j.get('name'))
                lo.append(float(j.find('limit').get('lower')))
                hi.append(float(j.find('limit').get('upper')))
                A = np.eye(4)
        self.tail, self.lower, self.upper, self.iterations = A, np.array(lo), np.array(hi), 80

    def quick(self, iterations=30):
        return self

    def run(self, q, jac=False):
        T, ax = np.eye(4), []
        for qi, (A, a, K, K2) in zip(q, self.seg):
            T = T @ A
            if jac:
                ax.append((T[:3, 3].copy(), T[:3, :3] @ a))
            R = np.eye(4)
            R[:3, :3] += np.sin(qi) * K + (1 - np.cos(qi)) * K2
            T = T @ R
        T = T @ self.tail
        return (T, np.array([np.r_[np.cross(w, T[:3, 3] - p), w] for p, w in ax]).T) if jac else T

    def fk(self, q):
        return self.run(q)

    def jacobian(self, q):
        return self.run(q, True)[1]

    def solve(self, G, seed):
        q = np.array(seed, float)
        for _ in range(self.iterations):
            T, J = self.run(q, True)
            e = np.r_[G[:3, 3] - T[:3, 3], Rotation.from_matrix(G[:3, :3] @ T[:3, :3].T).as_rotvec()]
            if np.linalg.norm(e[:3]) < 1e-6 and np.linalg.norm(e[3:]) < 1e-6:
                return 0, q, (0., 0.)
            q = np.clip(q + np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-8 * np.eye(6), e), -.3, .3), self.lower, self.upper)
        return -1, q, (1., 1.)


def joints(qa, qb, jaw_a=1., jaw_b=1.):
    st = {f'{P}{arm}_joint{i}': float(v) for arm, q in (('arm_a', qa), ('arm_b', qb)) for i, v in enumerate(q)}
    return {**st, f'{P}arm_a_gripper_width_joint': jaw_a, f'{P}arm_b_gripper_width_joint': jaw_b}


def local_urdf():
    """The cell's URDF with the mesh paths of this copy of the repo (they are absolute paths on the Jetson)."""
    with open('urdf/cell_robotiq.urdf') as f:
        text = re.sub(r'file://[^"]*?/urdf/', f'file://{ROOT}/urdf/', f.read())
    f = tempfile.NamedTemporaryFile('w', suffix='.urdf', delete=False)
    f.write(text)
    f.close()
    return f.name


URDF = local_urdf()
HOME = yaml.safe_load(open('calibration/home_pose.yaml'))
QA, QB = (np.array(HOME[arm]['joints_rad']) for arm in ('arm_a', 'arm_b'))
QB = np.r_[QB[:5], np.radians(336.4)]  # the robot stands one turn further than the saved pose says (12/22): near its limit
BOXES = M.ArmBoxes(URDF, .05)
F0 = BOXES.ch.transforms(joints(QA, QB))
GOAL = PP.dict_to_T(yaml.safe_load(open('calibration/place_goal.yaml'))['T_fixture_obj'])
T_OVERVIEW = pg.make_T(Rotation.from_euler('xyz', [180, 0, 90], degrees=True).as_matrix(), np.array([.85, .85, 1.35]))


def tf(a, b, stamp=None):
    return np.linalg.inv(F0[a]) @ F0[b]


KIN = {}


def kinematics(urdf, base, tip):
    if base not in KIN:
        KIN[base] = (M.RobotKinematics or Arm)(URDF, base, tip)
    return KIN[base]


T_W = {arm: F0[f'{arm}_base'] for arm in ('arm_a', 'arm_b')}
T_TOOL_TCP = {arm: tf(f'{arm}_tool0', f'{arm}_tcp') for arm in ('arm_a', 'arm_b')}
T_CAM_TCP = {'arm_b': np.linalg.inv(tf('arm_b_tool0', H.CAM_OPT)) @ T_TOOL_TCP['arm_b'],
             'arm_a': np.linalg.inv(tf('arm_a_tool0', H.CAM_A_OPT)) @ T_TOOL_TCP['arm_a']}


def in_view(cam, p, far=.9):
    """Does a ZED X Mini at `cam` (optical frame, world) see the point p?"""
    x, y, z = (np.linalg.inv(cam) @ np.r_[p, 1.])[:3]
    return .10 < z < far and abs(x / z) < np.tan(np.radians(50)) and abs(y / z) < np.tan(np.radians(37))


def plate_pose(p, tilt=15., towards=200., turn=0.):
    """Plate held at p (world, m), face up, tilted by `tilt` deg towards the compass direction `towards`, turned."""
    h = np.array([np.cos(np.radians(towards)), np.sin(np.radians(towards)), 0])
    n = np.cos(np.radians(tilt)) * np.array([0, 0, 1.]) + np.sin(np.radians(tilt)) * h
    x = np.array([np.cos(np.radians(turn)), np.sin(np.radians(turn)), 0])
    x = x - n * (x @ n)
    x /= np.linalg.norm(x)
    return pg.make_T(np.column_stack([x, np.cross(n, x), n]), np.array(p, float))


def seat_pose(x, y, yaw, z=.1857):
    return pg.make_T(Rotation.from_euler('zyx', [yaw, 1.5, .3], degrees=True).as_matrix(), np.array([x, y, z]))


UNDER_CAMERA = (.674, .395, .361)  # 30 cm in front of arm B's camera at HOME: where to hold the plate
BUSY = 'Streaming loop missed 50 ms deadline (one tick took 63 ms, CPU load 11.0 on 12 cores)'


class TooManyPrompts(Exception):
    pass


class Sim:
    def __init__(self, plate=None, engine_mm=(880., 1010.), seat=None, argv=(), seed=0, side='+x', sway=.0015, noise=.001,
                 noise_deg=1., moves=None, hiccups=0., arm_a_blind=False, stale_offset=0., tracker=7, features=1,
                 match_s=8., hidden=(), camera_off=0., jaw_file=None,
                 record=False, echo=False):
        """plate: how it is held (4x4, world). moves(t): where the hand moves it to, t s after the first Enter. hiccups:
        chance per move that the computer is too busy and the controller stops it. hidden: (from, to) s after the first Enter
        in which the camera does not see the plate. camera_off: arm B's camera sees everything this far (m) beside where it
        is, along the jaw. jaw_file: keep what the runs learn about that (default: this run starts without knowing it)."""
        self.P0 = plate_pose(UNDER_CAMERA, 20, -60, 40) if plate is None else plate
        self.engine, self.seat = list(engine_mm), seat_pose(.946, .966, -56) if seat is None else seat
        self.argv, self.rng, self.side = list(argv), np.random.default_rng(seed), side
        self.sway, self.noise, self.noise_deg, self.moves = sway, noise, noise_deg, moves
        self.hiccups, self.arm_a_blind, self.stale, self.match_s = hiccups, arm_a_blind, stale_offset, match_s
        self.tracker, self.features, self.hidden, self.record, self.echo = tracker, features, hidden, record, echo
        self.camera_off, self.jaw_file = camera_off, jaw_file
        self.t, self.q, self.jaw = 100., {'arm_a': QA.copy(), 'arm_b': QB.copy()}, 1.
        self.held, self.placed, self.true, self.hand_t = None, None, self.P0.copy(), None
        self.x, self.w, self.hist = np.zeros(3), np.zeros(3), collections.deque(maxlen=200)
        self.next_frame, self.next_record, self.frames = self.t, self.t, []
        self.heard = 0.
        self.said, self.gates, self.stage, self.stops, self.error = [], [], '', 0, None
        self.slowest_tick = 0.
        self.passed, self.hits = np.inf, 0  # how far off across the jaw the plate was when the fingertips passed its face

    # ---- time, the hand, the tracker
    def tick(self, dt):
        self.t += dt
        self.heard = real_time.thread_time()
        if self.t >= self.next_frame:
            self.next_frame += .1
            k = np.exp(-.1 / .8)  # slow sway of the hand (std per axis = sway)
            self.x = k * self.x + np.sqrt(1 - k * k) * self.sway * self.rng.normal(size=3)
            self.w = k * self.w + np.sqrt(1 - k * k) * np.radians(self.sway * 400) * self.rng.normal(size=3)
            if self.held is None and self.placed is None:
                T = self.P0.copy()
                T[:3, 3] += self.x + (self.moves(self.t - self.hand_t) if self.moves and self.hand_t else 0.)
                T[:3, :3] = Rotation.from_rotvec(self.w).as_matrix() @ T[:3, :3]
                self.true = T
                self.track(T)
        self.heard = real_time.thread_time()  # drawing the camera picture is not the robot's computing time
        if self.record and self.t >= self.next_record:
            self.next_record += 1 / 15
            self.frames.append(Obj(t=self.t - 100., qa=self.q['arm_a'].copy(), qb=self.q['arm_b'].copy(), jaw=self.jaw,
                                   plate=self.plate().copy(), stage=self.stage))

    def feedback_age(self):
        """As on the robot: joint feedback older than 0.3 s is refused. The Jetson computes ~4x slower than this."""
        if 4 * (real_time.thread_time() - self.heard) > .3:
            raise RuntimeError('Missing/stale hardware joint feedback')

    def spin(self, seconds):
        for _ in range(int(round(seconds / .02))):
            self.tick(.02)

    def track(self, T):
        cam = self.tcp('arm_b') @ np.linalg.inv(T_CAM_TCP['arm_b'])
        v = cam[:3, 3] - T[:3, 3]
        d = np.linalg.norm(v)
        if self.hand_t is None or self.t < self.hand_t + 1. or not in_view(cam, T[:3, 3]) or v @ T[:3, 2] / d < .37:
            return
        if self.hidden and self.hidden[0] < self.t - self.hand_t < self.hidden[1]:
            return
        Z = T.copy()
        Z[:3, 3] += self.noise * self.rng.normal(size=3) + self.tcp('arm_b')[:3, 0] * self.camera_off
        Z[:3, :3] = Rotation.from_rotvec(np.radians(self.noise_deg) * self.rng.normal(size=3)).as_matrix() @ Z[:3, :3]
        self.hist.append((self.t, Z))
        still, avg, _ = pg.steady(list(self.hist))
        self.link.on_plate(Obj(data=json.dumps(
            {'v': self.tracker, 'stamp': self.t, 'T': Z.reshape(-1).tolist(), 'T_avg': avg.reshape(-1).tolist(), 'fit': .9,
             'still_s': still, 'hand': self.side, 'lanes': [0, 0, 0], 'source': 'track', 'lost': False, 'cam_dist_m': float(d),
             'd_checked': True, 'tilt_deg': float(np.degrees(np.arccos(np.clip(T[2, 2], -1, 1))))})))

    # ---- arms, jaw
    def tcp(self, arm):
        return T_W[arm] @ kinematics(URDF, f'{arm}_base', f'{arm}_tcp').fk(self.q[arm])

    def plate(self):
        if self.placed is not None:
            return self.placed
        return self.true if self.held is None else self.tcp('arm_b') @ np.linalg.inv(T_TOOL_TCP['arm_b']) @ self.held

    def interruption(self, dur):
        """Seconds into the move at which the computer is too busy (or never)."""
        if self.rng.random() >= self.hiccups:
            return np.inf
        self.stops += 1
        return self.rng.uniform(0, dur)

    def servo(self, goal_fn, done_fn, vmax=.3, amax=.6, kp=2.5, vlin=None, fk=None, max_time=180., **_):
        self.spin(.3)
        q, v, t0, dt, stop, res = self.q['arm_b'], np.zeros(6), self.t, .01, self.interruption(6.), None
        while res is None and self.t - t0 < max_time:
            self.tick(dt)
            if self.t - t0 > stop:
                raise RuntimeError(BUSY)
            c = real_time.perf_counter()
            g = goal_fn(q, self.t - t0)
            goal = q if g is None else g
            res = done_fn(q, v, goal, self.t - t0)
            self.slowest_tick = max(self.slowest_tick, real_time.perf_counter() - c)
            self.fingertips()
            if res is None:
                q2, v = M.FC.servo_step(q, v, goal, dt, vmax, amax, kp)
                if vlin is not None:
                    speed = np.linalg.norm(fk(q2)[:3, 3] - fk(q)[:3, 3]) / dt
                    if speed > vlin:
                        v = v * vlin / speed
                        q2 = q + v * dt
                q = self.q['arm_b'] = q2
        self.spin(.25)
        return res or 'timeout', q

    def fingertips(self):
        """The open jaw has (85 - 76) / 2 mm of room on each side: further off, a fingertip lands on the plate."""
        rel = np.linalg.inv(self.true) @ self.tcp('arm_b')
        beside = rel[2, 3] < pg.TIP_PAST_TCP and rel[2, 2] < -.8 and abs(rel[0, 3]) < .05 and abs(rel[1, 3]) < .04
        if beside and self.passed == np.inf:
            self.passed = abs(rel[1, 3])
            self.hits += self.passed > .0047
        elif not beside:
            self.passed = np.inf

    def move(self, arm, curve, dur):
        assert np.max(np.abs(curve(0.) - self.q[arm])) < .004, 'the move does not start where the arm is'
        self.spin(.3)
        t0, stop = self.t, self.interruption(dur)
        while self.t - t0 < dur:
            if self.t - t0 > stop:
                raise RuntimeError(BUSY)
            self.tick(.02)
            self.q[arm] = np.asarray(curve(min(self.t - t0, dur)), float)
        self.spin(.25)

    def pair(self, goal_fn, done_fn, curve_a, dur_a, boxes, base, vmax=.3, amax=.6, kp=2.5, max_time=180., on_a_done=None, **_):
        self.spin(.3)
        t0, q, v, stop = self.t, self.q['arm_b'], np.zeros(6), self.interruption(dur_a + 4.)
        while self.t - t0 < max_time:
            if self.t - t0 > stop:
                raise RuntimeError(BUSY)
            self.tick(.01)
            t = self.t - t0
            self.q['arm_a'] = np.asarray(curve_a(min(t, dur_a)), float)
            g = goal_fn(q, t)
            r = done_fn(q, v, g, t)
            if r is not None and t >= dur_a:
                return r, q, self.q['arm_a']
            q, v = M.FC.servo_step(q, v, g, .01, vmax, amax, kp)
            self.q['arm_b'] = q
        return 'timeout', q, self.q['arm_a']

    def put_in(self):
        """How the person holds the plate between the open fingers (TCP frame): along the jaw, a bit off, turned and tilted."""
        r, s = self.rng, self.rng.choice([-1, 1])
        x = np.array([np.sin(np.radians(r.uniform(-4, 4))), s, 0])
        x /= np.linalg.norm(x)
        R = Rotation.from_euler('x', r.uniform(-5, 5), degrees=True).as_matrix() @ np.column_stack(
            [x, np.cross([0, 0, -1.], x), [0, 0, -1.]])
        return pg.make_T(R, np.array([0, r.uniform(-.018, .018), .0055 + r.uniform(-.004, .004)]))

    def close(self, target, speed, window):
        self.spin(.4)
        rel = np.linalg.inv(self.tcp('arm_b')) @ self.true  # the plate in the TCP frame
        if self.stage == 'give':
            rel = self.put_in()
        ok = (self.stage == 'give' or self.passed < .0047) and -.013 < rel[2, 3] < .017 and abs(rel[1, 3]) < .045
        for _ in range(12):
            self.jaw -= .01 if ok else .015
            self.spin(.1)
        self.spin(.8)
        if not ok:
            raise RuntimeError(f'jaw closed to {self.jaw:.3f} (< {window[0]}): missed the plate')
        # the jaw squares the plate up: centred across it, long side along it; how it is pitched about the jaw stays
        s = np.sign(rel[1, 0]) or 1.
        pitch, yaw = np.arctan2(rel[2, 0] * s, abs(rel[1, 0])), np.arctan2(-rel[0, 0] * s, abs(rel[1, 0])) * .3
        self.held = pg.tool0_top_frame([-np.sin(yaw) * s, np.cos(yaw) * s, 0], [.0005, rel[1, 3], 0],
                                       rel[2, 3] + pg.TABLE_INSERTION, T_TOOL_TCP['arm_b'])
        self.held[:3, :3] = Rotation.from_rotvec([pitch, 0, 0]).as_matrix() @ self.held[:3, :3]
        return self.jaw

    def open(self, target=1., speed=.1, **_):
        self.spin(.4)
        if self.interruption(1.) < np.inf:
            raise RuntimeError('Streaming deadline missed')
        if self.held is not None:
            plate, self.held = self.plate().copy(), None
            if self.stage == 'place':
                self.placed, self.error = plate, pg.place_error(self.seat, plate)
        while self.jaw < 1.:
            self.jaw = min(1., self.jaw + .015)
            self.spin(.1)
        self.spin(.3)
        return 1.

    # ---- cameras
    def clouds(self, topic, n):
        arm_a = topic == H.RAW_A
        if self.arm_a_blind:
            raise RuntimeError(f'no point cloud on {topic}')
        cam = self.tcp('arm_a') @ np.linalg.inv(T_CAM_TCP['arm_a']) if arm_a else T_OVERVIEW
        B, X = pg.bottom_frame(self.plate()), self.tcp('arm_b')
        v = cam[:3, 3] - B[:3, 3]
        seen = in_view(cam, B[:3, 3], 1.2) and v @ B[:3, 2] / np.linalg.norm(v) > .35
        self.spin(.35)
        out = []
        for _ in range(n):
            if not seen:
                out.append((np.zeros((0, 3)), cam[:3, 3]))
                continue
            f = self.rng.uniform([-.055, -.011, -.03], [.055, .011, .0187], (900, 3))  # the gripper's fingers
            f = f[np.abs(f[:, 0]) > .0385]
            Q = np.vstack([FACE * [1, -1, 1] @ B[:3, :3].T + B[:3, 3], f @ X[:3, :3].T + X[:3, 3]])
            u = (Q - cam[:3, 3]) / np.linalg.norm(Q - cam[:3, 3], axis=1, keepdims=True)
            out.append((Q + u * self.rng.normal(0, .0025, (len(Q), 1)) + self.rng.normal(0, .0007, Q.shape), cam[:3, 3]))
        return out

    def wrist_views(self, n=4):
        """Arm B's wrist camera (tool0 frame): the plate in the closed jaw, with the fingers on its long sides."""
        out = []
        for _ in range(n):
            f = self.rng.uniform([-.055, -.011, -.03], [.055, .011, .0187], (900, 3)) + T_TOOL_TCP['arm_b'][:3, 3]
            Q = np.vstack([FACE * [1, -1, 1] @ self.held[:3, :3].T + self.held[:3, 3], f[np.abs(f[:, 0]) > .0385]])
            out.append(Q + self.rng.normal(0, .0012, Q.shape) + [self.camera_off, 0., 0.])
        return out

    # ---- run main()
    def controller(self, arm):
        sim, other = self, {'arm_a': 'arm_b', 'arm_b': 'arm_a'}[arm]  # arm A's controller calls its arm 'arm_b' too

        def snapshot(which='arm_b'):
            sim.feedback_age()
            real = arm if which == 'arm_b' else other
            return sim.q[real].copy(), sim.jaw if real == 'arm_b' else 1.
        return Obj(snapshot=snapshot, reference=snapshot, acquire=lambda *a: sim.feedback_age(), set_start=lambda q, g: None, servo=sim.servo,
                   move=lambda curve, dur: sim.move(arm, curve, dur), close_watch=sim.close, open_jaw=sim.open, pair=sim.pair)

    def link_(self):
        link = H.Link.__new__(H.Link)
        link.node = Mock(count_publishers=lambda topic: self.features)
        link.msg, link.msg_t, link.seen_t, link.msg_a, link.msg_a_t = {'v': self.tracker}, -1e9, 0., None, 0.
        link.track, link._recent, link.grip_pub = collections.deque(maxlen=10), (None, None), Mock()
        link.joints, link.place, link.clouds, link.need_a = {H.JAW_B: 1.}, {}, None, False
        link.spin, link.lookup = self.spin, tf
        link.start_clouds, link.stop_clouds = lambda: None, lambda: []
        return link

    def place_planner(self, node, timeout_sec=0.):
        """The place planner's terminal (12 mm lower, --offset-mm 5.6 0, --yaw-offset-deg 1.5)."""
        self.spin(.1)
        if not os.path.exists('hand.yaml'):
            return
        h, up = yaml.safe_load(open('hand.yaml')), self.seat[:3, 2]
        f = PP.AutoFlip(Mock(), 'world', 'arm_b_tool0', 'jaw', T_TOOL_TCP['arm_b'])
        f.hand = {'a': np.array(h['a_tool']), 'c': np.array(h['c_tool_m']), 'dz': h['dz_m'], 'n': h.get('n_tool'),
                  'z_face': h.get('z_face_m'), 'source': 'handover', 'info': 'handover: ' + h['info']}
        f.update = lambda: None
        Tp, text = f.place(self.seat @ GOAL, self.seat)
        poses = [Tp.copy() for _ in range(3)]
        for T, dz in zip(poses, (.1, f.raise_m - .012, .1)):
            T[:3, 3] += up * dz
        poses = [PP.placement_correction(self.seat, [5.6 + self.stale, 0.], 1.5) @ T for T in poses]
        with open('calibration/last_place.yaml', 'w') as fh:
            yaml.safe_dump({'offset_mm': [5.6, 0.], 'yaw_offset_deg': 1.5}, fh)
        self.link.place.update(status=(self.t, text), wp=(self.t, Obj(header=Obj(frame_id='arm_b_base'), poses=[
            np.linalg.inv(T_W['arm_b']) @ T @ T_TOOL_TCP['arm_b'] for T in poses])))

    STAGES = (('=== Hold the plate', 'follow'), ('Going in', 'go in'), ('I have the plate', 'let go'), ('sure way', 'give'),
              ('seat picture...', 'seat'), ('Arm B shows', 'show'), ('Next: arm B places', 'enter'), ('Carry + place', 'place'),
              ('Handover complete', 'done'))

    def say(self, text):
        text = str(text)
        self.said.append((self.t - 100., text))
        if self.echo:
            print(f'{self.t - 100.:6.1f} {text}')
        for key, stage in self.STAGES:
            if key in text:
                self.stage = stage

    def gate(self, node, phrase):
        self.gates.append(phrase)
        if len(self.gates) > 14:
            raise TooManyPrompts
        self.spin(1.2)  # the person reads it and presses Enter
        self.hand_t = self.hand_t or self.t

    def go(self):
        sim = self
        self.link = self.link_()

        class Rehearsal(H.Handover):
            def controller(self, cfg):
                self.c, self.ca, self.cd = (sim.controller(arm) for arm in ('arm_b', 'arm_a', 'arm_b'))
                self.qa_park, self.qb_start = sim.q['arm_a'].copy(), sim.q['arm_b'].copy()
                return self.c

            def here(self):
                sim.spin(.3)
                return sim.q['arm_b'].copy(), sim.jaw

            def alive(self, seconds=0):
                pass

            def start_seat_job(self, out_dir, armed=False):
                t = sim.t
                self.seat_job = Obj(poll=lambda: 0 if sim.t > t + 4. + sim.match_s else None, t=t)

            def seat_job_state(self):
                return {'captured': sim.t > self.seat_job.t + 4., 'ok': True, 'message': 'seat matched (0.65 mm)'}

            def camera_frames(self, topic, n=1, timeout=8.):
                return sim.clouds(topic, n)

            def watch_jaw(self):
                pass

            def coach(self, ask):
                ask()

            def jaw_views(self):
                return sim.wrist_views()
        clock = Obj(time=lambda: self.t, monotonic=lambda: self.t, sleep=self.spin, strftime=lambda f: 'run')
        fakes = dict(say=self.say, gate=self.gate, time=clock, Handover=Rehearsal, Node=Mock(return_value=self.link.node),
                     rclpy=Mock(ok=lambda: True, spin_once=self.place_planner), Link=Mock(return_value=self.link),
                     SignalHandlerOptions=Mock(), preflight=lambda *a, **k: [], RobotKinematics=kinematics, run=lambda *a: '',
                     set_state=lambda *a, **k: None, IN_HAND_PATH='hand.yaml', HANDOVER_PATH='active.yaml',
                     ArmBoxes=lambda *a: BOXES, urdf_chain=lambda urdf, a, b: tf(a, b), pose_to_T=lambda T: T)
        seat = {'parent': 'world', 'child': 'place_fixture', 'translation': self.seat[:3, 3].tolist(),
                'rotation_xyzw': Rotation.from_matrix(self.seat[:3, :3]).as_quat().tolist()}
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                os.mkdir('calibration')
                for name, d in (('config.yaml', {'arms': {}}), (H.CAL, {'place_fixture': seat}),
                                (str(H.SCENE), {'engine': {'xy_mm': self.engine, 'size_mm': [200, 200], 'top_z_mm': 200}})):
                    with open(name, 'w') as f:
                        yaml.safe_dump(d, f)
                with patch.multiple(H, **fakes), patch.multiple(M.HT, say=self.say, time=clock), \
                        patch.object(jaw_centre, 'PATH', Path(self.jaw_file or f'{tmp}/jaw_centre.yaml')), \
                        patch.object(sys, 'argv', ['handover', '--execute', '--hand', '--urdf', URDF, *self.argv]), \
                        patch.object(sys, 'stdin', Mock(isatty=lambda: True)):
                    try:
                        H.main()
                        self.stop = None
                    except SystemExit as e:
                        self.stop = str(e)
                    except TooManyPrompts:
                        self.stop = 'asked for Enter again and again'
                    self.learned = jaw_centre.read()  # (m, measurements)
            finally:
                os.chdir(ROOT)
        self.text = '\n'.join(t for _, t in self.said)
        self.by_hand = 'sure way' in self.text
        return self

    def miss_mm(self):
        """How far the plate is from where it should be (--offset-mm 5.6 0 is on purpose)."""
        return float(np.hypot(self.error[0] - 5.6, self.error[1])) if self.error else np.inf


# engine blob centre (mm) and seat centre (m) of places the engine stood at
ENGINES = (((880., 1010.), (.946, .966)), ((920., 990.), (.998, .914)), ((895., 1162.), (1.038, 1.172)),
           ((930., 1090.), (.994, 1.153)), ((960., 960.), (1.0, .93)), ((1030., 1180.), (1.102, 1.163)))


def random_hold(k, wide=False, **kw):
    """A random way to hold the plate: within 5 cm of the spot under the camera, tilt up to 40 deg (wide: 12 cm, 60 deg)."""
    r = np.random.default_rng(1000 + k)
    engine, seat = ENGINES[k % len(ENGINES)]
    p = np.array(UNDER_CAMERA) + r.uniform(-1, 1, 3) * ([.12, .12, .08] if wide else [.05, .05, .04])
    return Sim(plate_pose(p, r.uniform(0, 60 if wide else 40), r.uniform(0, 360), r.uniform(0, 360)), engine,
               seat_pose(*seat, r.uniform(-180, 180)), seed=k, side='+x' if r.random() < .5 else '-x',
               sway=r.uniform(.0005, .0025), **kw)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        s = Sim(echo=True).go()
        print(f'\n{"placed" if s.error else "NOT placed"}, {s.t - 100:.0f} s, {len(s.gates)} x Enter, {s.miss_mm():.1f} mm off')
    else:
        runs = []
        for k in range(int(sys.argv[1])):
            s = random_hold(k).go()
            runs.append(s)
            print(f'{k:3d}: {"placed" if s.error else "NOT PLACED " + str(s.stop)}, {s.t - 100:.0f} s, {s.miss_mm():.1f} mm off'
                  + (', put in by hand' if s.by_hand else ''), flush=True)
        print(f'placed {sum(s.error is not None for s in runs)} of {len(runs)}, taken from the hand '
              f'{sum(s.error is not None and not s.by_hand for s in runs)}')
