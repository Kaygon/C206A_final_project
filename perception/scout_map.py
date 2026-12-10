"""Read-only three-camera snapshots and offline observed-surface fusion.

No robot commands. Capture only with both arms stationary and scene unchanged.
The output is NOT a collision map: robot returns and unknown space are retained.
"""
import argparse
from pathlib import Path
import time
import numpy as np

CAMERAS = ('arm_a_wrist_camera', 'arm_b_wrist_camera', 'overview_camera')


def transform_points(points, T):
    return np.asarray(points, dtype=np.float64) @ T[:3, :3].T + T[:3, 3]


def voxelize(points, size):
    """Return centers of occupied surface cells and number of input samples."""
    if not np.isfinite(size) or size <= 0:
        raise ValueError('Voxel size must be positive and finite')
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('Expected finite Nx3 points')
    ids, counts = np.unique(np.floor(points / size).astype(np.int64), axis=0,
                            return_counts=True)
    return (ids + .5) * size, counts


def decode_cloud_xyzrgb(msg):
    """Read aligned XYZ and packed RGB, retaining float RGB bit patterns."""
    fields = {f.name: f for f in msg.fields}
    endian = '>' if msg.is_bigendian else '<'
    def read(name, dtype, allowed):
        f = fields[name]
        if f.datatype not in allowed or f.count != 1 or f.offset + 4 > msg.point_step:
            raise ValueError(f'Unsupported PointCloud2 field: {name}')
        return np.ndarray((msg.height, msg.width), dtype=endian+dtype,
                          buffer=msg.data, offset=f.offset,
                          strides=(msg.row_step, msg.point_step)).reshape(-1)
    xyz = np.column_stack([read(k, 'f4', (7,)) for k in ('x','y','z')])
    color_field = next((k for k in ('rgb','rgba') if k in fields), None)
    rgb = None
    if color_field is not None:
        packed = read(color_field, 'u4', (6,7))
        rgb = np.column_stack(((packed >> 16) & 255,
                               (packed >> 8) & 255, packed & 255)).astype(np.uint8)
    keep = np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz, axis=1) > 1e-6)
    return xyz[keep], None if rgb is None else rgb[keep]


def voxelize_rgb(points, colors, size):
    """Same occupied voxel centers as voxelize(), with average RGB per voxel."""
    if colors is None:
        centers, counts = voxelize(points, size)
        return centers, counts, None
    points, colors = np.asarray(points), np.asarray(colors)
    if (points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape
            or not np.isfinite(points).all() or not np.isfinite(colors).all()
            or not np.isfinite(size) or size <= 0):
        raise ValueError('Invalid XYZ/RGB or voxel size')
    ids, inverse, counts = np.unique(np.floor(points / size).astype(np.int64),
                                     axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    sums = np.column_stack([np.bincount(inverse, weights=colors[:, k], minlength=len(ids))
                           for k in range(3)])
    rgb = np.clip(np.rint(sums / counts[:, None]), 0, 255).astype(np.uint8)
    return (ids + .5) * size, counts, rgb


def stationary_states(states, candidates, window=.15, tolerance=.003):
    """Require bracketing republished state samples and little joint motion.
    This is a diagnostic stationary check, not hardware freshness validation.
    """
    required = [f'sb_shoulder45_bimanual_{arm}_{suffix}' for arm in ('arm_a','arm_b')
                for suffix in [*(f'joint{i}' for i in range(6)), 'gripper_width_joint']]
    matches = {}
    for camera, (_, _, stamp) in candidates.items():
        rows = [(t,d) for t,d in states if abs(t-stamp)<=window*1e9 and all(k in d for k in required)]
        if len(rows)<3 or not min(t for t,_ in rows)<stamp<max(t for t,_ in rows):
            return None
        values = np.asarray([[d[k] for k in required] for _,d in rows])
        if np.any(np.ptp(values,axis=0)>tolerance):
            return None
        nearest = min(rows,key=lambda row:abs(row[0]-stamp))
        if abs(nearest[0]-stamp)>0.05e9:
            return None
        matches[camera] = nearest
    all_values=np.asarray([[d[k] for k in required] for _,d in matches.values()])
    if np.any(np.ptp(all_values,axis=0)>tolerance):
        return None
    return matches


def capture(args):
    # Local imports allow offline fusion on a non-ROS machine.
    import rclpy
    from rclpy.node import Node
    from rclpy.time import Time
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2, JointState
    from sensor_msgs_py import point_cloud2
    from tf2_ros import Buffer, TransformListener, TransformException
    from scipy.spatial.transform import Rotation
    from collections import deque

    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f'{out} exists; use a new capture directory')
    if not all(np.isfinite(v) and v > 0 for v in
               (args.timeout, args.max_age, args.max_skew)):
        raise ValueError('Timeout, max age and max skew must be positive')
    rclpy.init()
    node = Node('scout_map_capture')
    buffer = Buffer()
    listener = TransformListener(buffer, node)
    pending = {c: deque(maxlen=8) for c in args.cameras}
    subscriptions = []
    for camera in args.cameras:
        topic = f'/{camera}/zed_node/point_cloud/cloud_registered'
        subscriptions.append(node.create_subscription(
            PointCloud2, topic, lambda msg, c=camera: pending[c].append(msg),
            qos_profile_sensor_data))
        print('Listening:', topic, flush=True)
    states = deque(maxlen=400)
    def on_state(msg):
        if len(msg.name) != len(msg.position) or not np.isfinite(msg.position).all():
            return
        stamp = Time.from_msg(msg.header.stamp).nanoseconds
        if stamp > 0:
            states.append((stamp, dict(zip(msg.name, msg.position))))
    subscriptions.append(node.create_subscription(JointState, '/joint_states', on_state,
                                                  qos_profile_sensor_data))
    chosen = None
    matched_states = {}
    try:
        deadline = time.monotonic() + args.timeout
        # Allow TF and camera callbacks to populate; no robot commands.
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.05)
            now = node.get_clock().now().nanoseconds
            candidates = {}
            for c, queue in pending.items():
                for msg in reversed(queue):
                    stamp = Time.from_msg(msg.header.stamp)
                    age = (now - stamp.nanoseconds) / 1e9
                    if stamp.nanoseconds == 0 or not 0 <= age <= args.max_age:
                        continue
                    if args.with_joint_state and (not states or states[-1][0] <= stamp.nanoseconds):
                        continue
                    if not msg.header.frame_id:
                        continue
                    try:
                        tf = buffer.lookup_transform(args.frame, msg.header.frame_id, stamp).transform
                    except TransformException:
                        continue
                    candidates[c] = (msg, tf, stamp.nanoseconds)
                    break
            if len(candidates) == len(args.cameras):
                stamps = [v[2] for v in candidates.values()]
                if (max(stamps)-min(stamps))/1e9 <= args.max_skew:
                    if args.with_joint_state:
                        match = stationary_states(states, candidates)
                        if match is None:
                            continue
                        matched_states = match
                    chosen = candidates
                    break
        if chosen is None:
            raise RuntimeError('No complete fresh camera/TF snapshot. Check camera topics, TF and clocks; keep arms stationary.')
        records = {}
        for c, (msg, tf, stamp) in chosen.items():
            xyz, rgb = decode_cloud_xyzrgb(msg)
            if not len(xyz):
                raise RuntimeError(f'{c}: no valid depth points')
            r, t = tf.rotation, tf.translation
            T = np.eye(4)
            T[:3,:3] = Rotation.from_quat([r.x,r.y,r.z,r.w]).as_matrix()
            T[:3,3] = [t.x,t.y,t.z]
            if not np.isfinite(T).all():
                raise RuntimeError(f'{c}: invalid TF')
            records[c] = dict(xyz=xyz.astype(np.float32), T_map_camera=T,
                              stamp_ns=np.int64(stamp), camera=c,
                              source_frame=msg.header.frame_id, map_frame=args.frame)
            if rgb is not None:
                records[c]['rgb'] = rgb
            else:
                print(f'{c}: no packed RGB field; saving XYZ only', flush=True)
            if c in matched_states:
                js_stamp, js = matched_states[c]
                records[c].update(state_names=np.asarray(list(js)), state_values=np.asarray(list(js.values())),
                                  state_stamp_ns=np.int64(js_stamp))
        # Write only after all requested cameras passed capture checks.
        out.mkdir(parents=True, exist_ok=False)
        for c, data in records.items():
            np.savez_compressed(out / f'{c}.npz', **data)
            print(f'{c}: {len(data["xyz"]):,} points, frame {data["source_frame"]}', flush=True)
        print('Saved', out)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def fuse(args):
    output = Path(args.out)
    if output.exists() or output.with_suffix('.ply').exists():
        raise FileExistsError('Choose a new output name; existing data is not overwritten')
    if output.suffix != '.npz':
        raise ValueError('--out must end in .npz')
    if args.bounds is not None:
        low, high = np.asarray(args.bounds).reshape(3,2).T
        if not np.isfinite([low,high]).all() or np.any(low >= high):
            raise ValueError('Invalid bounds; use xmin xmax ymin ymax zmin zmax')
    files = []
    for d in args.views:
        selected = [p for p in sorted(Path(d).glob('*.npz'))
                    if p.stem in args.cameras]
        if not selected:
            raise FileNotFoundError(f'{d}: no snapshots from selected cameras')
        files.extend(selected)
    all_points, sources, origins, stamps, all_rgb = [], [], [], [], []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            if str(data['map_frame']) != args.frame:
                raise ValueError(f'{path}: inconsistent map frame')
            T = data['T_map_camera']
            points = transform_points(data['xyz'], T)
            rgb = data['rgb'] if 'rgb' in data else None
            if args.bounds is not None:
                keep = np.all((points >= low) & (points <= high), axis=1)
                points = points[keep]
                if rgb is not None: rgb = rgb[keep]
            all_points.append(points)
            all_rgb.append(rgb)
            sources.append(str(path))
            origins.append(T[:3,3])
            stamps.append(int(data['stamp_ns']))
    points = np.concatenate(all_points)
    if not len(points):
        raise RuntimeError('No points in requested workspace')
    if any(c is not None for c in all_rgb) and not all(c is not None for c in all_rgb):
        raise ValueError('Do not mix colored and XYZ-only snapshots')
    colors = np.concatenate(all_rgb) if all(c is not None for c in all_rgb) else None
    centers, counts, rgb = voxelize_rgb(points, colors, args.voxel)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, xyz=centers, counts=counts, voxel_size_m=args.voxel,
                        map_frame=args.frame, source_files=np.asarray(sources),
                        camera_origins=np.asarray(origins), stamp_ns=np.asarray(stamps),
                        **({'rgb': rgb} if rgb is not None else {}))
    if rgb is not None:
        from perception.fit_floor import write_ply
        write_ply(output.with_suffix('.ply'), centers, rgb)
    else:
        with output.with_suffix('.ply').open('w') as f:
            f.write(f'ply\nformat ascii 1.0\nelement vertex {len(centers)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n')
            np.savetxt(f, centers, fmt='%.6f')
    print(f'{len(files)} camera snapshots, {len(points):,} samples, {len(centers):,} occupied surface voxels')
    print('Saved', output, 'and', output.with_suffix('.ply'))
    print('DIAGNOSTIC ONLY: robot/table returns and unknown regions not classified.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('capture')
    c.add_argument('--out', required=True)
    c.add_argument('--cameras', nargs='+', choices=CAMERAS, default=list(CAMERAS))
    c.add_argument('--frame', default='world')
    c.add_argument('--timeout', type=float, default=30.)
    c.add_argument('--max-age', type=float, default=2.)
    c.add_argument('--max-skew', type=float, default=.5)
    c.add_argument("--with-joint-state", action="store_true", help="Require stationary timestamp-matched /joint_states")
    c.set_defaults(func=capture)
    f = sub.add_parser('fuse')
    f.add_argument('--views', nargs='+', required=True)
    f.add_argument('--cameras', nargs='+', choices=CAMERAS, default=list(CAMERAS),
                   help='Only fuse snapshots from these cameras')
    f.add_argument('--out', required=True)
    f.add_argument('--frame', default='world')
    f.add_argument('--voxel', type=float, default=.01)
    f.add_argument('--bounds', nargs=6, type=float, metavar='M')
    f.set_defaults(func=fuse)
    args = p.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
