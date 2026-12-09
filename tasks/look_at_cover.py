"""Move Arm B so its wrist camera looks straight down at the cover (or, --target engine, the engine).

Where the object is (--source auto picks the first that exists):
  --xy X Y           given by you (world, mm)
  overview           calibration/scene_latest.yaml from calibration/scene_locate.py (if < --max-age-min old)
  engine: seat       the last matched seat (place_fixture in calibration/camera_calibration.yaml)
  cover:  sam3       SAM3's /grasp/object_cloud (the cover must already be in the wrist camera's view)
Camera --height above the object top: cover 0.17 m (for SAM3), engine 0.35 m (for capture_view + fixture_match).
One joint move, ONE typed START. Not collision checked: the path is a joint interpolation, so watch
arm A, the engine and cables, and hold the E-stop.

  python -u -m tasks.look_at_cover                 # plan + print only
  python -u -m tasks.look_at_cover --execute
"""
import argparse
import os
import sys
import time

import numpy as np
import rclpy
import yaml
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import PointCloud2
from tf2_ros import Buffer, TransformListener

from motion_planning.motion_limits import MotionLimits
from motion_planning.robot_kinematics import RobotKinematics
from motion_planning.trajectory_planner import TrajectoryPlanner
from tasks.full_place import PREFIX, PlaceController, gate, stage_curve

sys.path.insert(0, 'calibration')
from place_planner import urdf_chain  # noqa: E402  (tool0 -> TCP of the IK URDF, not of the tf tree)

CAM = 'arm_b_wrist_camera_left_camera_frame_optical'
SCENE = 'calibration/scene_latest.yaml'


def T_of(tf):
    t, q = tf.transform.translation, tf.transform.rotation
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    T[:3, 3] = [t.x, t.y, t.z]
    return T


def cloud_xyz(msg):
    rec = np.frombuffer(bytes(msg.data), dtype=np.dtype({'names': ['x', 'y', 'z'], 'formats': ['<f4'] * 3,
                                                         'offsets': [0, 4, 8], 'itemsize': msg.point_step}))
    P = np.column_stack([rec['x'], rec['y'], rec['z']]).astype(float)
    return P[np.all(np.isfinite(P), axis=1)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--target', choices=['cover', 'engine'], default='cover')
    p.add_argument('--yes', action='store_true', help='skip the START prompt (already authorized by tasks.auto_demo)')
    p.add_argument('--height', type=float, default=None, help='camera height above the target (m); cover 0.17, engine 0.35')
    p.add_argument('--xy', type=float, nargs=2, help='object centre in world (mm)')
    p.add_argument('--max-wrist-z', type=float, default=0.85,
                   help='refuse if the wrist stack rises above this world z (m): the overhead beam')
    p.add_argument('--source', choices=['auto', 'overview', 'seat', 'sam3'], default='auto')
    p.add_argument('--max-age-min', type=float, default=180., help='older overview scenes are ignored (auto)')
    p.add_argument('--cover-z', type=float, default=.083, help='cover top height in world (m), used with --xy')
    p.add_argument('--cover-zmin', type=float, default=.03, help='SAM3 detections lower than this (m) are ignored')
    p.add_argument('--cover-zmax', type=float, default=.15, help='SAM3 detections higher than this (m) are not on the table')
    p.add_argument('--velocity', type=float, default=.15)
    p.add_argument('--acceleration', type=float, default=.40)
    p.add_argument('--max-travel-deg', type=float, default=120., help='refuse bigger joint moves')
    p.add_argument('--urdf', default='urdf/cell_robotiq.urdf')
    p.add_argument('--config', default='config.yaml')
    a = p.parse_args()
    if a.height is None:
        a.height = .17 if a.target == 'cover' else .35
    if a.execute and not a.yes and not sys.stdin.isatty():
        p.error('Physical execution requires an interactive terminal')
    limits = MotionLimits(a.velocity, a.acceleration, 1.)
    model = RobotKinematics(a.urdf, 'arm_b_base', 'arm_b_tcp')
    limits.check_urdf(a.urdf, model.names)
    with open(a.config) as f:
        cfg = yaml.safe_load(f)['arms']

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node('look_at_cover')
    buf = Buffer(cache_time=Duration(seconds=30.))
    tfl = TransformListener(buf, node)
    seen, rejected = [], []

    def on_cloud(msg):
        if msg.width < 50:
            return
        try:
            T = T_of(buf.lookup_transform('world', msg.header.frame_id, Time.from_msg(msg.header.stamp),
                                          timeout=Duration(seconds=.2)))
        except Exception:
            return
        P = cloud_xyz(msg) @ T[:3, :3].T + T[:3, 3]
        size = np.ptp(P[:, :2], axis=0) * 1000
        z = float(np.median(P[:, 2]))
        if 40 <= size.max() <= 160 and a.cover_zmin <= z <= a.cover_zmax:  # cover-sized, lying on the table
            seen.append((np.median(P, axis=0), len(P)))
        else:
            rejected.append((size.max(), z))
    seat = (yaml.safe_load(open('calibration/camera_calibration.yaml')) or {}).get('place_fixture')
    src = 'given --xy'
    if a.target == 'engine':
        a.cover_z = seat['translation'][2] if seat else .186
    if a.xy is None and a.source in ('auto', 'overview'):
        scene = None
        if os.path.exists(SCENE):
            scene = yaml.safe_load(open(SCENE)) or {}
            age = (time.time() - scene.get('stamp', 0)) / 60
            if a.source == 'auto' and age > a.max_age_min:
                print(f'Overview scene is {age:.0f} min old: not used (run calibration/scene_locate.py --capture)')
                scene = None
        if scene and a.target in scene:
            a.xy = scene[a.target]['xy_mm']
            a.cover_z = scene[a.target]['top_z_mm'] / 1000
            src = f"overview camera, {scene['time']}"
        elif a.source == 'overview':
            raise SystemExit(f'No {a.target} in {SCENE}: run python3 calibration/scene_locate.py --capture')
    if a.target == 'engine' and a.xy is None:
        if seat is None or a.source == 'sam3':
            raise SystemExit('No engine position: run calibration/scene_locate.py --capture, or give --xy X Y (mm)')
        a.xy = [v * 1000 for v in seat['translation'][:2]]
        src = 'last matched seat'
    cloud_sub = None
    if a.xy is None:
        cloud_sub = node.create_subscription(PointCloud2, '/grasp/object_cloud', on_cloud, 5)
    try:
        c = PlaceController(node, cfg, {})
        end = time.monotonic() + 20.
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.05)
            if a.xy is not None and time.monotonic() > end - 18.:
                break
            if len(seen) >= 4:
                break
        if cloud_sub is not None:  # no point-cloud work during the move (it stalls the 5 ms streaming loop)
            node.destroy_subscription(cloud_sub)
        if a.xy is not None:
            target = np.array([a.xy[0] / 1000, a.xy[1] / 1000, np.nan])
        else:
            if len(seen) < 3:
                hint = (f' Ignored {len(rejected)} detections not on the table (last: {rejected[-1][0]:.0f} mm wide at '
                        f'z {rejected[-1][1] * 1000:.0f} mm).' if rejected else '')
                raise RuntimeError('SAM3 did not report a cover lying on the table.' + hint +
                                   ' Move the camera so the cover is in view, or give --xy X Y (mm)')
            pts = np.array([s[0] for s in seen[-4:]])
            if np.max(np.ptp(pts[:, :2], axis=0)) > .03:
                raise RuntimeError(f'Cover position not stable between views ({np.ptp(pts[:, :2], axis=0) * 1000} mm): '
                                   'SAM3 may be locking onto something else')
            target = np.median(pts, axis=0)
            src = f'SAM3 ({seen[-1][1]} points)'

        # current state
        state = {}
        for arm in ('arm_a', 'arm_b'):
            q, g = c.snapshot(arm)
            for i, v in enumerate(q):
                state[f'{PREFIX}{arm}_joint{i}'] = float(v)
            state[f'{PREFIX}{arm}_gripper_width_joint'] = float(g)
        c.frozen = state
        q0, jaw = c.reference('arm_b')
        T_wc = T_of(buf.lookup_transform('world', CAM, Time()))
        T_tool0_c = T_of(buf.lookup_transform('arm_b_tool0', CAM, Time()))
        T_tool0_tcp = urdf_chain(a.urdf, 'arm_b_tool0', 'arm_b_tcp')
        T_c_tcp = np.linalg.inv(T_tool0_c) @ T_tool0_tcp
        T_bw = T_of(buf.lookup_transform('arm_b_base', 'world', Time()))
        if np.isnan(target[2]):
            target[2] = a.cover_z
        # desired camera: optical z straight down; try image headings around the current one and several IK
        # seeds (current joints, wrist variants, the taught place pose), keep the smallest joint move
        z = np.array([0., 0., -1.])
        x0 = T_wc[:3, 0] - (T_wc[:3, 0] @ z) * z
        x0 = x0 / np.linalg.norm(x0) if np.linalg.norm(x0) > 1e-3 else np.array([1., 0., 0.])
        planner = TrajectoryPlanner(model, a.velocity, a.acceleration)
        seeds = [q0]
        for d in (np.pi / 2, -np.pi / 2, np.pi):
            s5 = q0.copy(); s5[5] += d; seeds.append(s5)
            s3 = q0.copy(); s3[3] += d; seeds.append(s3)
        seeds += [np.radians(v) for v in ([-21.7, -53.4, -103.8, 23.6, 74.7, 9.6], [-60., -33., -105., 24., 51., -126.],
                                          [-32.6, -58.2, -102.1, 30.0, 67.4, -13.4])]
        best = None
        for k in range(12):
            ang = np.radians(30 * ((k + 1) // 2) * (1 if k % 2 else -1)) if k else 0.
            cz, sz = np.cos(ang), np.sin(ang)
            x = np.array([cz * x0[0] - sz * x0[1], sz * x0[0] + cz * x0[1], 0.])
            T_wc_goal = np.eye(4)
            T_wc_goal[:3, :3] = np.column_stack([x, np.cross(z, x), z])
            T_wc_goal[:3, 3] = target + np.array([0, 0, a.height])
            goal = T_bw @ T_wc_goal @ T_c_tcp
            for seed in seeds:
                try:
                    q = planner.ik(goal, seed)
                except ValueError:
                    continue
                cost = np.max(np.abs(q - q0))
                if best is None or cost < best[0]:
                    best = (cost, q)
            if best is not None and best[0] < np.radians(60):
                break
        if best is None:
            raise RuntimeError('No IK solution for a straight-down view from there: lower --height, or move the arm '
                               'closer by hand first')
        q1 = best[1]
        travel = np.degrees(np.max(np.abs(q1 - q0)))
        traj = planner.plan_joint_trajectory(q0, q1)
        curve, dur = stage_curve(traj, 0, 1.)
        z_path = np.array([(np.linalg.inv(T_bw) @ T)[2, 3] for T in traj.tcp])  # TCP height in world
        dip = min(z_path[0], z_path[-1]) - z_path.min()
        # wrist stack (TCP back along its axis through tool0, wrist, camera mount ~0.35 m): highest point, world z
        top = np.array([max((np.linalg.inv(T_bw) @ T @ np.array([0, 0, -d, 1]))[2] for d in (0., .15, .25, .35))
                        for T in traj.tcp])
        print(f'{a.target.capitalize()} (world, from {src}): x {target[0] * 1000:.0f} y {target[1] * 1000:.0f} z {target[2] * 1000:.0f} mm', flush=True)
        print(f'Camera now x {T_wc[0, 3] * 1000:.0f} y {T_wc[1, 3] * 1000:.0f} z {T_wc[2, 3] * 1000:.0f} mm -> '
              f'goal {a.height * 100:.0f} cm straight above the {a.target}', flush=True)
        print(f'Joint move {dur:.1f} s, largest joint travel {travel:.0f} deg, end (deg) '
              f'{np.round(np.degrees(q1), 1).tolist()}. NOT collision checked.', flush=True)
        print(f'TCP lowest on the way {dip * 1000:.0f} mm below the lower end point.', flush=True)
        tcp_gap = z_path[-1] - target[2]  # fingertip (TCP) height above the object top at the end
        print(f'Fingertips end {tcp_gap * 1000:.0f} mm above the {a.target} top.', flush=True)
        if tcp_gap < .025:
            raise RuntimeError(f'Fingertips would end only {tcp_gap * 1000:.0f} mm above the {a.target}: use a larger --height')
        print(f'Wrist top: now {top[0] * 1000:.0f} mm, highest on the way {top.max() * 1000:.0f} mm, '
              f'limit {a.max_wrist_z * 1000:.0f} mm (overhead frame).', flush=True)
        if dip > .05:
            raise RuntimeError('The joint move dips > 5 cm on the way: move the arm higher by hand first')
        if top.max() > a.max_wrist_z:
            raise RuntimeError(f'The wrist would rise to {top.max() * 1000:.0f} mm, above --max-wrist-z '
                               f'{a.max_wrist_z * 1000:.0f} mm (overhead beam). Move the arm lower/closer by hand, or lower --height')
        if travel > a.max_travel_deg:
            raise RuntimeError(f'Joint travel {travel:.0f} deg > {a.max_travel_deg:.0f}: move the arm closer by hand first')
        if not a.execute:
            print('READ ONLY (no --execute). No robot commands.', flush=True)
            return
        if not a.yes:
            gate(node, 'START')
        try:
            tfl.unregister()  # no tf callbacks inside the 5 ms streaming loop
        except Exception:
            pass
        c.hold_before, c.hold_after, c.acquire_s, c.max_rate = .3, 2., .3, limits.execution_velocity
        c.acquire()
        c.move(curve, dur)
        print(f'Camera above the {a.target}.', flush=True)
    except KeyboardInterrupt:
        print('Interrupted. Inspect robot.', flush=True)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
