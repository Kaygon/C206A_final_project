#!/usr/bin/env python3
"""Step 1: save test frames from one wrist camera.

For each frame it saves the rectified colour image, the registered depth and the camera_info
that carry the SAME time stamp, into perception/eval/frames/<camera>/:

    frame_00_rgb.png            colour, 8-bit BGR on disk (what cv2.imread gives back)
    frame_00_depth.npy          float32, metres, same size as the colour image, NaN/inf = no depth
    frame_00_camera_info.yaml   K, D, size, frame_id, stamp, and the measured table distance

It only subscribes to three topics of the chosen camera. It publishes nothing, does not use the
GPU, and never talks to the arms.

Needs running: cameras.launch.py (with depth on).
Usage:  python3 perception/save_frames.py --camera arm_b_wrist_camera
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

WRIST_CAMERAS = ["arm_a_wrist_camera", "arm_b_wrist_camera"]
KEEP_PER_TOPIC = 15  # messages kept while waiting for the other two topics (9 MB each)


def image_msg_to_bgr(msg):
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    if msg.encoding in ("bgra8", "rgba8"):
        image = rows[:, : msg.width * 4].reshape(msg.height, msg.width, 4)
        code = cv2.COLOR_BGRA2BGR if msg.encoding == "bgra8" else cv2.COLOR_RGBA2BGR
        return cv2.cvtColor(image, code)
    if msg.encoding in ("bgr8", "rgb8"):
        image = rows[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
        return image.copy() if msg.encoding == "bgr8" else cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    raise ValueError(f"unsupported colour encoding {msg.encoding}")


def depth_msg_to_metres(msg):
    if msg.encoding == "32FC1":
        rows = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.step // 4)
        return rows[:, : msg.width].copy()
    if msg.encoding == "16UC1":  # millimetres, 0 = no depth
        rows = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.step // 2)
        depth = rows[:, : msg.width].astype(np.float32) / 1000.0
        depth[depth == 0] = np.nan
        return depth
    raise ValueError(f"unsupported depth encoding {msg.encoding}")


def fit_table_plane(depth, K, step=8, iterations=300, threshold_m=0.005, seed=0):
    """RANSAC plane through the depth points (camera optical frame). The table is ASSUMED to be
    the biggest plane in view. Returns a dict, or None if there is not enough depth."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    v, u = np.mgrid[0 : depth.shape[0] : step, 0 : depth.shape[1] : step]
    z = depth[::step, ::step]
    valid = np.isfinite(z) & (z > 0)
    if valid.sum() < 100:
        return None
    z = z[valid].astype(np.float64)
    points = np.column_stack([(u[valid] - cx) * z / fx, (v[valid] - cy) * z / fy, z])
    rng = np.random.default_rng(seed)
    best_inliers = None
    for _ in range(iterations):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-9:
            continue
        normal /= length
        inliers = np.abs((points - a) @ normal) < threshold_m
        if best_inliers is None or inliers.sum() > best_inliers.sum():
            best_inliers = inliers
    if best_inliers is None or best_inliers.sum() < 50:
        return None
    centre = points[best_inliers].mean(axis=0)
    normal = np.linalg.svd(points[best_inliers] - centre)[2][-1]
    if normal[2] > 0:  # make the normal point from the table towards the camera
        normal = -normal
    # Plane: normal . p + d = 0, so the camera (origin) is |d| from the plane.
    d = float(-normal @ centre)
    return {
        "normal": [float(x) for x in normal],
        "d": d,
        "distance_m": abs(d),
        "inlier_fraction": float(best_inliers.mean()),
        "tilt_deg": float(np.degrees(np.arccos(min(1.0, abs(normal[2]))))),
    }


class Collector(Node):
    def __init__(self, camera):
        super().__init__("sam3_save_frames")
        base = f"/{camera}/zed_node"
        self.topics = {
            "rgb": f"{base}/rgb/color/rect/image",
            "depth": f"{base}/depth/depth_registered",
            "info": f"{base}/rgb/color/rect/camera_info",
        }
        self.buffers = {name: {} for name in self.topics}
        self.counts = {name: 0 for name in self.topics}
        types = {"rgb": Image, "depth": Image, "info": CameraInfo}
        for name, topic in self.topics.items():
            self.create_subscription(
                types[name], topic, lambda msg, name=name: self.store(name, msg),
                qos_profile_sensor_data,
            )

    def store(self, name, msg):
        buffer = self.buffers[name]
        buffer[(msg.header.stamp.sec, msg.header.stamp.nanosec)] = msg
        self.counts[name] += 1
        for stamp in sorted(buffer)[:-KEEP_PER_TOPIC]:
            del buffer[stamp]

    def pop_matched(self):
        """Newest (stamp, rgb, depth, info) present on all three topics, or None."""
        common = set(self.buffers["rgb"]) & set(self.buffers["depth"]) & set(self.buffers["info"])
        if not common:
            return None
        stamp = max(common)
        matched = tuple(self.buffers[name][stamp] for name in ("rgb", "depth", "info"))
        for buffer in self.buffers.values():
            buffer.clear()
        return (stamp, *matched)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", default="arm_b_wrist_camera", choices=WRIST_CAMERAS)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between saved frames")
    parser.add_argument("--timeout", type=float, default=30.0, help="give up after this long without a frame")
    parser.add_argument("--out", default=None, help="default: perception/eval/frames/<camera>")
    args = parser.parse_args()

    out = Path(args.out) if args.out else Path(__file__).resolve().parent / "eval" / "frames" / args.camera
    if out.exists() and any(out.glob("frame_*")):
        sys.exit(f"{out} already holds frames. Nothing overwritten: pass --out <new folder>.")
    out.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    node = Collector(args.camera)
    print(f"camera {args.camera}, saving {args.count} frames to {out}")
    for name, topic in node.topics.items():
        print(f"  {name:5s} {topic}")

    saved, distances, last_save, last_progress = 0, [], 0.0, time.time()
    try:
        while saved < args.count:
            rclpy.spin_once(node, timeout_sec=0.1)
            if time.time() - last_progress > args.timeout:
                print(f"\nno matched frame for {args.timeout:.0f} s. Messages received: {node.counts}")
                print("  rgb 0   -> cameras.launch.py not running, or setup.bash not sourced")
                print("  depth 0 -> depth is off (depth_mode in cameras.yaml) or the topic name differs")
                print("  all > 0 -> the three topics do not share a time stamp; tell Claude")
                sys.exit(1)
            if time.time() - last_save < args.interval:
                continue
            matched = node.pop_matched()
            if matched is None:
                continue
            stamp, rgb_msg, depth_msg, info = matched
            bgr = image_msg_to_bgr(rgb_msg)
            depth = depth_msg_to_metres(depth_msg)
            K = np.array(info.k, dtype=float).reshape(3, 3)
            valid = np.isfinite(depth) & (depth > 0)
            h, w = depth.shape
            centre = depth[h // 2 - 50 : h // 2 + 50, w // 2 - 50 : w // 2 + 50]
            centre_valid = centre[np.isfinite(centre) & (centre > 0)]
            centre_m = float(np.median(centre_valid)) if centre_valid.size else float("nan")
            plane = fit_table_plane(depth, K) if depth.shape == bgr.shape[:2] else None

            stem = f"frame_{saved:02d}"
            cv2.imwrite(str(out / f"{stem}_rgb.png"), bgr)
            np.save(out / f"{stem}_depth.npy", depth)
            with open(out / f"{stem}_camera_info.yaml", "w") as info_file:
                yaml.safe_dump({
                    "camera": args.camera,
                    "stamp": {"sec": stamp[0], "nanosec": stamp[1]},
                    "frame_id": info.header.frame_id,
                    "width": info.width, "height": info.height,
                    "K": K.tolist(), "D": [float(x) for x in info.d],
                    "distortion_model": info.distortion_model,
                    "rgb_encoding": rgb_msg.encoding, "depth_encoding": depth_msg.encoding,
                    "depth_shape": list(depth.shape),
                    "valid_depth_fraction": float(valid.mean()),
                    "centre_depth_m": centre_m,
                    "table_plane": plane,
                }, info_file, sort_keys=False)

            line = (f"{stem}: stamp {stamp[0]}.{stamp[1]:09d}  colour {bgr.shape[1]}x{bgr.shape[0]}  "
                    f"depth {w}x{h}  fx {K[0, 0]:.1f}  valid depth {100 * valid.mean():.0f}%  "
                    f"centre {centre_m:.3f} m")
            if plane:
                distances.append(plane["distance_m"])
                line += (f"  table plane {plane['distance_m']:.3f} m "
                         f"(tilt {plane['tilt_deg']:.0f} deg, {100 * plane['inlier_fraction']:.0f}% of depth points)")
            else:
                line += "  table plane: NOT FOUND"
            print(line)
            if depth.shape != bgr.shape[:2]:
                print("  WARNING: depth and colour have different sizes; depth is not pixel-registered as saved")
            saved += 1
            last_save = last_progress = time.time()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    print(f"\nsaved {saved} frames to {out}")
    if distances:
        print(f"camera-to-table distance (perpendicular, biggest plane in the depth image): "
              f"median {np.median(distances):.3f} m, range {min(distances):.3f}-{max(distances):.3f} m")
        print("  This assumes the table is the biggest flat surface in view.")


if __name__ == "__main__":
    main()
