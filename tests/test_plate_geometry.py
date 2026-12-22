"""Offline checks of perception/plate_geometry.py with a synthetic plate held by a hand.
  python3 -m pytest -q tests/test_plate_geometry.py      (or: python3 tests/test_plate_geometry.py)"""
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from perception import plate_geometry as pg  # noqa: E402

RNG = np.random.default_rng(0)
MODEL, POLY, TPL = pg.plate_model(3.0)


def plate_pose(tilt_deg=20, yaw_deg=30, p=(0.9, 0.8, 0.45)):
    R = Rotation.from_euler('zx', [yaw_deg, tilt_deg], degrees=True).as_matrix()
    return pg.make_T(R, np.array(p))


def scene_for(T, hand='+x', noise=0.0015, occlude=True):
    """Face points (dense, noisy) + rim + a hand blob at one end; world frame."""
    m, _, _ = pg.plate_model(1.5)
    face = m[m[:, 2] == 0]
    if occlude and hand in ('+x', '-x'):  # fingers cover the last 2 cm of that end
        s = 1 if hand == '+x' else -1
        face = face[s * face[:, 0] < s * (0.035 if s > 0 else -0.030)]
    pts = [face]
    if hand in ('+x', '-x'):
        s = 1 if hand == '+x' else -1
        x0 = POLY[:, 0].max() if s > 0 else POLY[:, 0].min()
        g = RNG.uniform([-0.025, -0.04, -0.03], [0.05, 0.04, 0.025], (900, 3))
        g[:, 0] = x0 + s * np.abs(g[:, 0]) - s * 0.02
        g = g[(s * (g[:, 0] - x0) > 0.004) | (g[:, 2] > 0.01)]  # not inside the plate
        pts.append(g)
    P = np.vstack(pts)
    P = P + RNG.normal(0, noise, P.shape)
    return P @ T[:3, :3].T + T[:3, 3]


def test_widths():
    w_flat, w_round = pg.width_at(POLY, -0.015), pg.width_at(POLY, 0.015)
    print(f'width at -15 mm {w_flat * 1000:.1f} mm, +15 mm {w_round * 1000:.1f} mm')
    assert 0.065 < w_round < 0.080 and 0.070 < w_flat < 0.080


def test_frame_and_icp():
    T = plate_pose()
    scene = pg.voxel(scene_for(T, '+x'), 0.003)
    cam = T[:3, 3] + T[:3, 2] * 0.3
    # SAM3-like cover points: the visible face only (the mask stops at the fingers)
    m, _, _ = pg.plate_model(2.0)
    face = m[(m[:, 2] == 0) & (m[:, 0] < 0.033)] + RNG.normal(0, 0.0015, (1, 3))
    face = face @ T[:3, :3].T + T[:3, 3]
    T0, info = pg.frame_from_points(face, cam)
    assert T0 is not None, info
    d, a = pg.pose_delta(T0, T)
    print('frame_from_points', info, f'{d * 1000:.1f} mm {np.degrees(a):.1f} deg')
    assert d < 0.012 and np.degrees(a) < 8
    # ICP from a perturbed start (hand moved 2 cm, 8 deg since the last frame)
    Tp = pg.make_T(Rotation.from_euler('xyz', [5, -4, 6], degrees=True).as_matrix() @ T[:3, :3],
                   T[:3, 3] + np.array([0.015, -0.012, 0.008]))
    Ti, fit, rmse = pg.icp(MODEL, scene, Tp)
    d, a = pg.pose_delta(Ti, T)
    print(f'icp, whole plate: {d * 1000:.1f} mm {np.degrees(a):.2f} deg fit {fit:.2f}')
    for side in ('+x', '?'):
        Ti, q = pg.track(scene, Tp, side, POLY)
        assert Ti is not None, q
        d, a = pg.pose_delta(Ti, T)
        e = T[:3, :3].T @ (Ti[:3, 3] - T[:3, 3])
        print(f'track (hand {side}): {d * 1000:.1f} mm (x {e[0] * 1000:+.1f} y {e[1] * 1000:+.1f} z {e[2] * 1000:+.1f}) '
              f'{np.degrees(a):.2f} deg', {k: round(v, 2) for k, v in q.items()})
        assert d < 0.004 and np.degrees(a) < (1.5 if side == '+x' else 6) and q['fit'] > 0.6
    Ti, q = pg.track(scene, Tp, '+x', POLY)
    e = T[:3, :3].T @ (Ti[:3, 3] - T[:3, 3])
    assert np.abs(e).max() < 0.003 and np.degrees(pg.pose_delta(Ti, T)[1]) < 1.5
    # from the rough SAM3 frame (mask stops at the fingers)
    Ti, q = pg.track(scene, T0, '+x', POLY)
    d, a = pg.pose_delta(Ti, T)
    print(f'track from the SAM3 frame: {d * 1000:.1f} mm {np.degrees(a):.2f} deg')
    assert d < 0.003


def test_hand_side():
    for hand in ('+x', '-x'):
        T = plate_pose(10, -40)
        scene = pg.voxel(scene_for(T, hand), 0.004)
        side, counts = pg.hand_side(scene, T, POLY)
        print(hand, side, counts)
        assert side == hand
    side, counts = pg.hand_side(pg.voxel(scene_for(plate_pose(), 'none'), 0.004), plate_pose(), POLY)
    assert side == '?', counts


def test_grasp_pose():
    T = plate_pose(0, 0)
    G, w = pg.grasp_pose(T, '+x', np.eye(3), POLY)
    assert np.allclose(G[:3, 2], -T[:3, 2]) and abs(G[:3, 0] @ T[:3, 1]) > 0.99
    assert (G[:3, 3] - T[:3, 3]) @ T[:3, 0] < 0  # grabbed on the half away from the hand
    assert np.isclose((G[:3, 3] - T[:3, 3]) @ T[:3, 2], -pg.GRASP_INSERTION)
    # fingertips: past the whole edge of the plate, but not far out below it (the hand is there)
    below = pg.TIP_PAST_TCP + pg.GRASP_INSERTION - pg.THICKNESS
    assert 0 <= below < .006
    assert pg.grasp_pose(T, 'side', np.eye(3), POLY)[0] is None


def test_still():
    T = plate_pose()
    hist = []
    for k in range(40):  # 4 s at 10 Hz: moving for 1.5 s, then still with 1.5 mm jitter
        t = k * 0.1
        p = T[:3, 3] + (np.array([0.05 * (1.5 - t), 0, 0]) if t < 1.5 else 0) + RNG.normal(0, 0.0015, 3)
        hist.append((t, pg.make_T(T[:3, :3], p)))
    s = pg.still_seconds(hist)
    print(f'still for {s:.1f} s')
    assert 2.0 <= s <= 2.6


def test_in_hand():
    T_tool0_tcp = pg.make_T(np.eye(3), np.array([0, 0, 0.1422]))
    # cover held 15 mm off-centre along its length, turned 30 deg, face 3 mm deeper than a table grasp
    yaw, off = np.radians(30), 0.015
    R = Rotation.from_euler('z', yaw).as_matrix()
    centre = np.array([0.0, 0.0, 0.1422 - pg.TABLE_INSERTION - 0.003]) - R @ np.array([-off, 0, 0])
    views = []
    m, _, _ = pg.plate_model(1.5)
    for _ in range(4):
        P = m[m[:, 2] == 0] @ R.T + centre
        views.append(P + RNG.normal(0, 0.001, P.shape))
    r = pg.in_hand(views, T_tool0_tcp)
    ang = np.degrees(np.arctan2(r['a_tool'][1], r['a_tool'][0]))
    print({k: np.round(v, 4) if isinstance(v, np.ndarray) else round(v, 2) for k, v in r.items()}, f'{ang:.1f} deg')
    assert abs(ang - 30) < 3
    assert np.linalg.norm(r['c_tool_m'][:2] - centre[:2]) < 0.004
    assert abs(r['dz_m'] + 0.003) < 0.0015 and r['tilt_deg'] < 2





def test_round_end_check():
    """The tracker fits the D both ways round (held end left out); the right way must fit clearly better."""
    for hand in ('+x', '-x'):
        T = plate_pose(15, 70)
        scene = pg.voxel(scene_for(T, hand), 0.0025)
        right, q1 = pg.track(scene, T, hand, POLY)
        flip = np.diag([-1., -1., 1., 1.])
        other = '-x' if hand == '+x' else '+x'
        wrong, q2 = pg.track(scene, T @ flip, other, POLY)
        print(f'hand {hand}: right way fit {q1["fit"]:.2f}, turned round fit {q2["fit"] if wrong is not None else None}')
        assert wrong is None or q1['fit'] - q2['fit'] > 0.08


def test_servo_profile():
    """Follower: smooth start/stop, no overshoot, caps respected, tracks a moving goal."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    import importlib.util
    spec = importlib.util.spec_from_file_location('fc', os.path.join(os.path.dirname(__file__), '..', 'control',
                                                                      'follow_controller.py'))
    src = open(spec.origin).read().split('class FollowController')[0]
    ns = {}
    exec(src.replace('from tasks.full_place import PlaceController', '').replace('import rclpy', '')
         .replace('from rclpy.qos import QoSProfile, ReliabilityPolicy', '')
         .replace('from sensor_msgs.msg import JointState', ''), ns)
    step = ns['servo_step']
    dt, vmax, amax, kp = .005, .35, .8, 2.5
    q, v = np.zeros(6), np.zeros(6)
    goal = np.array([.5, -.2, 0, 0, 0, .1])
    qs, vs = [], []
    for _ in range(int(6 / dt)):
        q, v = step(q, v, goal, dt, vmax, amax, kp)
        qs.append(q.copy()); vs.append(v.copy())
    qs, vs = np.array(qs), np.array(vs)
    acc = np.diff(vs, axis=0) / dt
    over = np.max((qs[:, 0] - goal[0]))
    print(f'step 0.5 rad: max v {np.abs(vs).max():.3f}, max a {np.abs(acc).max():.3f}, overshoot {over * 1000:.2f} mrad, '
          f'final err {np.abs(qs[-1] - goal).max() * 1000:.3f} mrad')
    assert np.abs(vs).max() <= vmax + 1e-9 and np.abs(acc).max() <= amax + 1e-6
    assert over < 0.002 and np.abs(qs[-1] - goal).max() < 1e-3
    # goal moving at 0.1 rad/s, stops after 3 s: lag stays small, then settles
    q, v = np.zeros(6), np.zeros(6)
    lag = []
    for k in range(int(5 / dt)):
        g = np.full(6, .1 * min(k * dt, 3.))
        q, v = step(q, v, g, dt, vmax, amax, kp)
        if 1.5 < k * dt < 3:
            lag.append(np.abs(g - q).max())
    print(f'moving goal: lag {max(lag) * 1000:.0f} mrad, final err {np.abs(q - .3).max() * 1000:.2f} mrad')
    assert max(lag) < .06 and np.abs(q - .3).max() < 2e-3



def test_overview_grip():
    """Plate in the gripper shown bottom-up to a far camera (4 mm depth noise): grip recovered from the outline."""
    T_tool0_tcp = pg.make_T(np.eye(3), np.array([0, 0, 0.1422]))
    true = pg.tool0_top_frame([0.1, 1.0, 0], [0.004, -0.016, 0], -0.002, T_tool0_tcp)
    est = pg.tool0_top_frame([0.0, 1.0, 0], [0.0, -0.010, 0], 0.0, T_tool0_tcp)  # wrist estimate, a bit off
    T_w_tool0 = pg.make_T(Rotation.from_euler('xyz', [160, 20, 40], degrees=True).as_matrix(), np.array([.9, .8, .55]))
    m, _, _ = pg.plate_model(2.0)
    face = m[m[:, 2] == 0]
    Tb = pg.bottom_frame(T_w_tool0 @ true)
    pts = face @ Tb[:3, :3].T + Tb[:3, 3]
    fing = RNG.uniform([-0.011, -0.05, -0.02], [0.011, 0.05, 0.03], (800, 3))  # pads on the long edges, in TCP
    fing = fing[np.abs(fing[:, 1]) > 0.039]
    Ttcp = T_w_tool0 @ T_tool0_tcp
    pts = np.vstack([pts, fing @ Ttcp[:3, :3].T + Ttcp[:3, 3]])
    view = Tb[:3, 2]  # camera looks along the face normal: ZED noise is mostly along the ray
    frames = [pts + RNG.normal(0, .004, (len(pts), 1)) * view + RNG.normal(0, .001, pts.shape) for _ in range(5)]
    P = pg.voxel(np.vstack(frames), 0.003, mean=True)
    T_fit, q, margin = pg.fit_both_ways(P, pg.bottom_frame(T_w_tool0 @ est), POLY)
    meas = np.linalg.inv(T_w_tool0) @ pg.top_from_bottom(T_fit)
    a, c, dz, tilt = pg.tool_plate(meas, T_tool0_tcp)
    a_t, c_t, dz_t, _ = pg.tool_plate(true, T_tool0_tcp)
    print(f'overview grip: centre err {np.linalg.norm(c - c_t) * 1000:.1f} mm, round end err '
          f'{np.degrees(np.arccos(np.clip(a @ a_t, -1, 1))):.1f} deg, dz {dz * 1000:+.1f} (true {dz_t * 1000:+.1f}) mm, '
          f'tilt {tilt:.1f} deg, fit {q["fit"]:.2f}, margin {margin:.2f}')
    assert np.linalg.norm(c - c_t) < 0.003 and a @ a_t > np.cos(np.radians(3)) and abs(dz - dz_t) < 0.003

if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f()
            print('ok', name)
