#!/usr/bin/env python3
"""Save one wrist-camera view (colour + depth + intrinsics + camera pose) for offline work.

Hold the arm still above the thing you want to capture (cover on the table, or the engine seat),
about 0.25-0.35 m away, camera looking down. Then:

  python3 calibration/capture_view.py --name cover
  python3 calibration/capture_view.py --name engine

Saves calibration/captures/<name>_<time>/:
  rgb.png         colour image
  depth.npy       float32 depth in metres (median of --frames images, NaN = no data)
  depth_view.jpg  coloured depth preview
  meta.yaml       K, image size, optical frame, T_world_optical (4x4)
"""
import argparse
import os
import time

import cv2
import numpy as np
import yaml

import calib_common as cc


def depth_median(frames):
    """np.nanmedian over the frames (list of equal-sized arrays, NaN = no data), ~4x faster: this ran for several seconds
    on a busy Jetson with the arm waiting for it."""
    stack = np.stack(frames)
    out = np.empty(stack.shape[1:], np.float32)
    for k in range(0, stack.shape[1], 100):
        s = np.sort(stack[:, k:k + 100], axis=0)                    # NaN sorts to the end
        n = np.sum(np.isfinite(s), axis=0)
        lo, hi = np.maximum(n - 1, 0) // 2, np.minimum(np.maximum(n, 1) // 2, len(s) - 1)
        out[k:k + 100] = (np.take_along_axis(s, lo[None], 0)[0] + np.take_along_axis(s, hi[None], 0)[0]) / 2
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", default="arm_b_wrist_camera")
    parser.add_argument("--name", default="view")
    parser.add_argument("--frames", type=int, default=15, help="depth images to median-filter")
    args = parser.parse_args()

    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    config = cc.load_config()
    node = cc.make_camera_node([args.camera], "capture_view")
    depths = []

    def on_depth(msg):
        if len(depths) < args.frames:
            row = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.step // 4)[:, :msg.width]
            depths.append(np.where(np.isfinite(row) & (row > 0), row, np.nan).copy())

    node.create_subscription(Image, f"/{args.camera}/zed_node/depth/depth_registered", on_depth,
                             qos_profile_sensor_data)
    try:
        image, info = node.wait_for_camera(args.camera)
        K, _ = cc.camera_info_to_K_D(info)
        optical = info.header.frame_id
        T_world_opt = node.lookup_still(config["world_frame"], optical)
        end = time.time() + 10
        while len(depths) < args.frames and time.time() < end:
            time.sleep(0.02)
        if len(depths) < 3:
            raise RuntimeError("no depth images. Check: ros2 topic list | grep depth")
        bgr = cc.image_msg_to_bgr(node.latest(args.camera)[0])
        node.lookup_still(config["world_frame"], optical, wait_s=0.05)
        print("frames taken: the camera may move now", flush=True)
        # depth frames can arrive at different sizes (several publishers / resolutions):
        # keep the most common size, then bring it to the colour image size if needed
        shapes = {}
        for d in depths:
            shapes[d.shape] = shapes.get(d.shape, 0) + 1
        if len(shapes) > 1:
            print(f"  depth sizes seen: {shapes}")
        target = (int(info.height), int(info.width))
        shape = target if target in shapes else max(shapes, key=shapes.get)
        depths = [d for d in depths if d.shape == shape]
        if shape != target:
            print(f"  resizing depth {shape} -> {target}")
            depths = [cv2.resize(d, (target[1], target[0]), interpolation=cv2.INTER_NEAREST) for d in depths]
        depth = depth_median(depths)
        if depth.shape != bgr.shape[:2]:
            raise RuntimeError(f"depth {depth.shape} and colour {bgr.shape[:2]} sizes differ")

        folder = os.path.join(cc.FOLDER, "captures", f"{args.name}_{time.strftime('%m%d_%H%M%S')}")
        os.makedirs(folder, exist_ok=True)
        cv2.imwrite(os.path.join(folder, "rgb.png"), bgr)
        np.save(os.path.join(folder, "depth.npy"), depth)
        valid = np.isfinite(depth)
        lo, hi = np.nanpercentile(depth, [2, 98])
        view = np.nan_to_num(np.clip((depth - lo) / max(hi - lo, 1e-6) * 255, 0, 255)).astype(np.uint8)
        view = cv2.applyColorMap(view, cv2.COLORMAP_JET)
        view[~valid] = 0
        cv2.imwrite(os.path.join(folder, "depth_view.jpg"), view)
        meta = {
            "camera": args.camera,
            "optical_frame": optical,
            "width": int(info.width),
            "height": int(info.height),
            "K": np.asarray(K).tolist(),
            "T_world_optical": T_world_opt.tolist(),
            "depth_frames": len(depths),
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(os.path.join(folder, "meta.yaml"), "w") as f:
            yaml.safe_dump(meta, f, sort_keys=False)
        print(f"saved {folder}")
        print(f"  depth valid {valid.mean() * 100:.0f}%, median distance {np.nanmedian(depth):.3f} m")
    finally:
        cc.shutdown(node)


if __name__ == "__main__":
    main()
