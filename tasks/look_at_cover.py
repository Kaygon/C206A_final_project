"""Move Arm B so its wrist camera looks straight down at the cover (or, --target engine, the seat).

Cover: from SAM3 (/grasp/object_cloud) or --xy, camera --height above (default 0.28 m).
Engine: the last matched seat (place_fixture in calibration/camera_calibration.yaml) or --xy,
camera 0.35 m above, for capture_view + fixture_match.

Where the cover is comes from SAM3 (/grasp/object_cloud, even from far away: only the centre is used),
or from --xy X Y (world, mm, e.g. from calibration/scene_locate.py).
One joint move, ONE typed START. Not collision checked: the path is a joint interpolation, so watch
arm A, the engine and cables, and hold the E-stop.

  python -u -m tasks.look_at_cover                 # plan + print only
  python -u -m tasks.look_at_cover --execute
"""
import argparse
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
    p.add_argument('--height', type=float, default=None, help='camera height above the target (m); cover 0.28, engine 0.35')
    p.add_argument('--xy', type=float, nargs=2, help='cover centre in world (mm) instead of SAM3')
    p.add_argument('--cover-z', type=float, default=.083, help='cover top height in world (m), used with --xy')
    p.add_argument('--velocity', type=float, default=.25)
    p.add_argument('--acceleration', type=float, default=.40)
    p.add_argument('--max-travel-deg', type=float, default=120., help='refuse bigger joint moves')
    p.add_argument('--urdf', default='urdf/cell_robotiq.urdf')
    p.add_argument('--config', default='config.yaml')
    a = p.parse_args()
    if a.height is None:
        a.height = .28 if a.target == 'cover' else .35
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
    TransformListener(buf, node)
    seen = []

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
        if 40 <= size.max() <= 160:  # roughly cover-sized (far views are noisy)
            seen.append((np.median(P, axis=0), len(P)))
    seat = (yaml.safe_load(open('calibration/camera_calibration.yaml')) or {}).get('place_fixture')
    if a.target == 'engine' and a.xy is None:
        if seat is None:
            raise SystemExit('No place_fixture in calibration/camera_calibration.yaml: give --xy X Y (mm)')
        a.xy = [v * 1000 for v in seat['translation'][:2]]
    if a.target == 'engine':
        a.cover_z = seat['translation'][2] if seat else .186
    if a.xy is None:
        node.create_subscription(PointCloud2, '/grasp/object_cloud', on_cloud, 5)
    try:
        c = PlaceController(node, cfg, {})
        end = time.monotonic() + 20.
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.05)
            if a.xy is not None and time.monotonic() > end - 18.:
                break
            if len(seen) >= 4:
                break
        if a.xy is not None:
            target = np.array([a.xy[0] / 1000, a.xy[1] / 1000, np.nan])
            src = 'last matched seat' if a.target == 'engine' else 'given --xy'
        else:
            if len(seen) < 3:
                raise RuntimeError('SAM3 did not report the cover (/grasp/object_cloud). Is SAM3 running and the cover in view?')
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
        # desired camera: optical z straight down, keep the current image heading (x) as much as possible
        z = np.array([0., 0., -1.])
        x = T_wc[:3, 0] - (T_wc[:3, 0] @ z) * z
        x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-3 else np.array([1., 0., 0.])
        R = np.column_stack([x, np.cross(z, x), z])
        T_wc_goal = np.eye(4)
        T_wc_goal[:3, :3], T_wc_goal[:3, 3] = R, target + np.array([0, 0, a.height])
        goal = T_bw @ T_wc_goal @ T_c_tcp

        planner = TrajectoryPlanner(model, a.velocity, a.acceleration)
        q1 = planner.ik(goal, q0)
        if abs(q1[5] - q0[5]) > np.pi:  # same camera view with the wrist turned the short way
            alt = T_bw @ T_wc_goal @ np.diag([-1., -1., 1., 1.]) @ T_c_tcp
            try:
                q2 = planner.ik(alt, q0)
                if np.max(np.abs(q2 - q0)) < np.max(np.abs(q1 - q0)):
                    q1 = q2
            except ValueError:
                pass
        travel = np.degrees(np.max(np.abs(q1 - q0)))
        traj = planner.plan_joint_trajectory(q0, q1)
        curve, dur = stage_curve(traj, 0, 1.)
        z_path = np.array([(np.linalg.inv(T_bw) @ T)[2, 3] for T in traj.tcp])  # TCP height in world
        dip = min(z_path[0], z_path[-1]) - z_path.min()
        print(f'{a.target.capitalize()} (world, from {src}): x {target[0] * 1000:.0f} y {target[1] * 1000:.0f} z {target[2] * 1000:.0f} mm', flush=True)
        print(f'Camera now x {T_wc[0, 3] * 1000:.0f} y {T_wc[1, 3] * 1000:.0f} z {T_wc[2, 3] * 1000:.0f} mm -> '
              f'goal {a.height * 100:.0f} cm straight above the {a.target}', flush=True)
        print(f'Joint move {dur:.1f} s, largest joint travel {travel:.0f} deg, end (deg) '
              f'{np.round(np.degrees(q1), 1).tolist()}. NOT collision checked.', flush=True)
        print(f'TCP lowest on the way {dip * 1000:.0f} mm below the lower end point.', flush=True)
        if dip > .05:
            raise RuntimeError('The joint move dips > 5 cm on the way: move the arm higher by hand first')
        if travel > a.max_travel_deg:
            raise RuntimeError(f'Joint travel {travel:.0f} deg > {a.max_travel_deg:.0f}: move the arm closer by hand first')
        if not a.execute:
            print('READ ONLY (no --execute). No robot commands.', flush=True)
            return
        if not a.yes:
            gate(node, 'START')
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
