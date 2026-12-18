"""Measure how far the placed cover is from the seat (read only, no robot motion).

After a pick and place, put the wrist camera above the seat:
  python -u -m tasks.look_at_cover --target engine --source seat --height 0.25 --execute
keep SAM3 running, then:
  python -u -m tasks.check_place

Uses SAM3's /grasp/object_cloud (the cover lying on the seat) and the matched seat (place_fixture in
calibration/camera_calibration.yaml). Prints the cover centre and direction error in the seat frame
(x = towards the round end, y = left of it), logs it to calibration/place_errors.yaml and prints the
average of the logged runs with the place_planner flags that would cancel it:
  python3 calibration/place_planner.py run --check --offset-mm DX DY --yaw-offset-deg DYAW
Only correct an error that repeats (same direction, similar size) over 2-3 runs.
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
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from tf2_ros import Buffer, TransformListener

from tasks.look_at_cover import T_of, cloud_xyz

sys.path.insert(0, 'calibration')
from cover_heading import heading_xy  # noqa: E402

LOG = 'calibration/place_errors.yaml'


def quat_to_R(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--views', type=int, default=8)
    p.add_argument('--no-log', action='store_true')
    p.add_argument('--clear-log', action='store_true', help='forget earlier runs (after changing the offsets)')
    a = p.parse_args()
    if a.clear_log and os.path.exists(LOG):
        os.remove(LOG)
        print(f'cleared {LOG}')
    if a.clear_log:
        return
    seat = (yaml.safe_load(open('calibration/camera_calibration.yaml')) or {}).get('place_fixture')
    if seat is None:
        raise SystemExit('no place_fixture: match the seat first')
    o = np.array(seat['translation'], float)
    R = quat_to_R(*seat['rotation_xyzw'])
    fx = R[:2, 0] / np.linalg.norm(R[:2, 0])
    fy = np.array([-fx[1], fx[0]])

    rclpy.init()
    node = Node('check_place')
    buf = Buffer(cache_time=Duration(seconds=30.))
    TransformListener(buf, node)
    found = []

    def on_cloud(msg):
        if msg.width < 50 or len(found) >= a.views:
            return
        try:
            T = T_of(buf.lookup_transform('world', msg.header.frame_id, Time.from_msg(msg.header.stamp),
                                          timeout=Duration(seconds=.2)))
        except Exception:
            # 12/18: SAM3's clouds are ~1 s old and this node's tf buffer starts empty, so every lookup at the
            # cloud's time failed silently and check_place said "SAM3 did not see the cover". The arm holds
            # still above the seat here, so the newest transform is the same one.
            try:
                T = T_of(buf.lookup_transform('world', msg.header.frame_id, Time(), timeout=Duration(seconds=.2)))
            except Exception as e:
                print(f'  view skipped: no tf world <- {msg.header.frame_id} ({str(e)[:80]})', flush=True)
                return
        P = cloud_xyz(msg) @ T[:3, :3].T + T[:3, 3]
        near = (np.abs(P[:, 2] - o[2]) < .03) & (np.linalg.norm(P[:, :2] - o[:2], axis=1) < .09)
        if near.sum() < 200:
            m = np.median(P, axis=0)
            d = m - o
            print(f'  view skipped: {near.sum()} cover points on the seat (of {len(P)}); SAM3\'s cover is at '
                  f'x {m[0] * 1000:.0f} y {m[1] * 1000:.0f} z {m[2] * 1000:.0f} mm = {np.hypot(*d[:2]) * 1000:.0f} mm '
                  f'sideways, {d[2] * 1000:+.0f} mm up from the matched seat', flush=True)
            return
        try:
            h = heading_xy(P[near, :2])
        except ValueError as e:
            print(f'  view skipped: {e}', flush=True)
            return
        if h['contrast_mm'] < 4:
            print(f'  view skipped: round end unclear ({h["contrast_mm"]:.1f} mm)', flush=True)
            return
        found.append((np.asarray(h['center_mm'], float) / 1000, np.asarray(h['axis'], float), int(near.sum())))

    node.create_subscription(PointCloud2, '/grasp/object_cloud', on_cloud, 5)
    end = time.monotonic() + 30
    while rclpy.ok() and len(found) < a.views and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=.1)
    node.destroy_node()
    rclpy.try_shutdown()
    if len(found) < 3:
        raise SystemExit('SAM3 did not see the cover on the seat (need 3 views). Camera above the seat? '
                         'SAM3 running?')
    c = np.median([f[0] for f in found], axis=0)
    axis = np.mean([f[1] for f in found], axis=0)
    d = c - o[:2]
    dx, dy = float(d @ fx) * 1000, float(d @ fy) * 1000
    yaw = float(np.degrees(np.arctan2(axis @ fy, axis @ fx)))
    spread = np.max(np.ptp([f[0] for f in found], axis=0)) * 1000
    print(f'Seat (world) x {o[0] * 1000:.1f} y {o[1] * 1000:.1f} mm; cover centre x {c[0] * 1000:.1f} y {c[1] * 1000:.1f} mm '
          f'({len(found)} views, spread {spread:.1f} mm)')
    print(f'Placement error in the seat frame: {dx:+.1f} mm along x (to the round end), {dy:+.1f} mm along y, '
          f'yaw {yaw:+.1f} deg  -> {np.hypot(dx, dy):.1f} mm off')
    slide = None
    if os.path.exists('calibration/last_place.yaml'):
        lp = yaml.safe_load(open('calibration/last_place.yaml')) or {}
        if np.allclose(lp.get('seat_mm', [0, 0, 0])[:2], o[:2] * 1000, atol=1.0):
            off = (fx * lp['offset_mm'][0] + fy * lp['offset_mm'][1]) / 1000  # seat-frame correction that was applied
            R_tcp = np.array(lp['tcp_world'])[:3, :3]
            slide = (R_tcp.T @ np.r_[d - off, 0.0])[:2] * 1000  # residual in the hand
            slide = slide + np.array(lp.get('hand_offset_mm', [0.0, 0.0]))  # plus the correction already applied
            print(f'In the gripper (place TCP frame, {"FLIP" if lp["flip"] else "no flip"}): cover was {slide[0]:+.1f} mm along '
                  f'TCP x (jaw closing axis), {slide[1]:+.1f} mm along TCP y from where the camera saw it before the grasp (total, incl. --hand-offset-mm)')
    if abs(yaw) > 90:
        print('  cover is turned ~180 deg: the round end is on the wrong side (flip decision wrong)')
    if a.no_log:
        return
    runs = (yaml.safe_load(open(LOG)) if os.path.exists(LOG) else None) or []
    runs.append({'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'dx_mm': round(dx, 1), 'dy_mm': round(dy, 1),
                 'yaw_deg': round(yaw, 1)})
    if slide is not None:
        runs[-1].update({'slide_x_mm': round(float(slide[0]), 1), 'slide_y_mm': round(float(slide[1]), 1)})
    with open(LOG, 'w') as f:
        yaml.safe_dump(runs, f, sort_keys=False)
    arr = np.array([[r['dx_mm'], r['dy_mm'], r['yaw_deg']] for r in runs if abs(r['yaw_deg']) < 90])
    if len(arr):
        m, s = arr.mean(axis=0), arr.std(axis=0)
        print(f'{len(arr)} logged runs: mean error dx {m[0]:+.1f} dy {m[1]:+.1f} mm yaw {m[2]:+.1f} deg '
              f'(spread +-{s[0]:.1f} / {s[1]:.1f} mm / {s[2]:.1f} deg)')
        # no manual command: the in-hand offset below is applied automatically
        pass

    sl = np.array([[r['slide_x_mm'], r['slide_y_mm']] for r in runs if 'slide_x_mm' in r])
    if len(sl):
        m, sd = sl.mean(axis=0), sl.std(axis=0)
        print(f'{len(sl)} runs in the gripper frame: cover off-centre {m[0]:+.1f} mm along the jaw closing axis '
              f'(+-{sd[0]:.1f}), {m[1]:+.1f} mm across it (+-{sd[1]:.1f})')
        md = np.median(sl[-5:], axis=0)
        print(f'Applied automatically on the next run (median of the last {min(len(sl), 5)}): place planner hand offset '
              f'{md[0]:+.1f} / {md[1]:+.1f} mm, grasp shifted {-md[0]:+.1f} mm along the jaw axis. Nothing to type.')


if __name__ == '__main__':
    main()
