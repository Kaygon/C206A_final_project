#!/usr/bin/env python3
"""Coarse pose of the machine part (engine cover seat) from one wrist camera: rim plane + mounting holes.

Point the arm_b wrist camera down at the cover seat from ~0.3 m, hold still, run:
  python3 calibration/scan_fixture.py                          # detect, save debug image, list holes
  python3 calibration/scan_fixture.py --origin 0 --xaxis 1     # same + save the frame and the yaml

1. median of N depth frames -> 3D points (left optical frame)
2. table plane (RANSAC), then the rim plane = flat face above the table, roughly parallel to it
3. holes = small round gaps in the rim plane; centre pixel -> ray -> intersect the rim plane
4. frame: origin = hole --origin, x = towards hole --xaxis, z = rim normal (up)
Outputs: calibration/check/scan_fixture.jpg (look at it!), 'place_fixture_coarse' in
camera_calibration.yaml, calibration/fixture_points.yaml (hole positions for touch_fixture.py).
"""
import argparse
import os
import time

import cv2
import numpy as np
import yaml

import calib_common as cc


def ransac_plane(points, threshold, iterations=800, normal_hint=None, max_angle_deg=None, seed=0):
    """Best plane (n, d) with n.p + d = 0 and its inlier mask. Optional normal constraint."""
    rng = np.random.default_rng(seed)
    sample = points[rng.choice(len(points), min(len(points), 20000), replace=False)]
    best, best_count = None, 0
    cos_limit = np.cos(np.radians(max_angle_deg)) if max_angle_deg else None
    for _ in range(iterations):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(b - a, c - a)
        length = np.linalg.norm(n)
        if length < 1e-9:
            continue
        n /= length
        if cos_limit is not None and abs(n @ normal_hint) < cos_limit:
            continue
        count = int(np.sum(np.abs(sample @ n - n @ a) < threshold))
        if count > best_count:
            best, best_count = (n, -n @ a), count
    if best is None:
        raise RuntimeError("no plane found")
    n, d = best
    for _ in range(3):  # refine with SVD on inliers
        inl = points[np.abs(points @ n + d) < threshold]
        center = inl.mean(axis=0)
        n = np.linalg.svd(inl - center, full_matrices=False)[2][-1]
        d = -n @ center
    if n @ (-center) < 0:  # normal points towards the camera (camera at origin)
        n, d = -n, -d
    return n, d, np.abs(points @ n + d) < threshold


def detect_fixture(depth, K, roi=0.6, min_height=0.02, threshold=0.002, hole_mm=5.0, max_tilt_deg=25, box=None):
    """depth: (H, W) metres, NaN invalid. Returns dict with rim plane, holes (optical frame) and masks."""
    H, W = depth.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    v, u = np.mgrid[0:H, 0:W]
    valid = np.isfinite(depth) & (depth > 0.1) & (depth < 2.0)
    xyz = np.dstack([(u - cx) * depth / fx, (v - cy) * depth / fy, depth])
    pts = xyz[valid]
    n_t, d_t, _ = ransac_plane(pts, 0.004)
    height = xyz @ n_t + d_t  # positive on the camera side of the table
    m = (1 - roi) / 2
    if box is None:
        box = (int(W * m), int(H * m), int(W * (1 - m)), int(H * (1 - m)))
    in_roi = np.zeros_like(valid)
    in_roi[box[1]:box[3], box[0]:box[2]] = True
    cand = valid & in_roi & (height > min_height)
    if cand.sum() < 500:
        raise RuntimeError(f"only {cand.sum()} points above the table in the box. Move the camera over the part.")
    # Several flat faces can be in the box (rim, plate inside, fins). Find up to 4 planes and keep
    # the HIGHEST one (closest to the camera) that still has a reasonable number of points: the rim.
    pts = xyz[cand]
    planes, remaining = [], np.ones(len(pts), bool)
    for k in range(4):
        if remaining.sum() < 300:
            break
        try:
            n_k, d_k, inl = ransac_plane(pts[remaining], threshold, normal_hint=n_t,
                                         max_angle_deg=max_tilt_deg, seed=k)
        except RuntimeError:
            break
        if inl.sum() < max(300, 0.03 * len(pts)):
            break
        mean_h = float(np.mean(pts[remaining][inl] @ n_t + d_t))
        planes.append((mean_h, n_k, d_k, int(inl.sum())))
        idx = np.flatnonzero(remaining)
        remaining[idx[inl]] = False
    if not planes:
        raise RuntimeError("no flat face found in the box")
    plane_list = [(round(h * 1000, 1), c) for h, _, _, c in sorted(planes, key=lambda p: -p[0])]
    _, n_r, d_r, _ = max(planes, key=lambda p: p[0])
    dist = np.where(valid, np.abs(xyz @ n_r + d_r), np.inf)
    rim = (dist < threshold) & in_roi
    z_mean = float(np.median(depth[rim]))
    hole_px = fx * hole_mm / 1000 / z_mean
    k = max(3, int(round(hole_px * 2.5)) | 1)
    closed = cv2.morphologyEx(rim.astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
    gaps = (closed & ~rim).astype(np.uint8)
    count, labels, stats, cents = cv2.connectedComponentsWithStats(gaps, 8)
    expected = np.pi * (hole_px / 2) ** 2
    ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(hole_px) | 1),) * 2)
    holes_px = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if not (0.3 * expected < area < 3.0 * expected):
            continue
        if max(w, h) / max(1, min(w, h)) > 1.7 or area / (w * h) < 0.5:
            continue
        comp = (labels == i).astype(np.uint8)
        ring = cv2.dilate(comp, ring_k).astype(bool) & ~comp.astype(bool)
        if rim[ring].mean() < 0.7:  # must be surrounded by rim
            continue
        holes_px.append(cents[i])
    holes_px = np.array(holes_px).reshape(-1, 2)
    if len(holes_px):
        c = holes_px.mean(axis=0)
        order = np.argsort(-np.arctan2(-(holes_px[:, 1] - c[1]), holes_px[:, 0] - c[0]) % (2 * np.pi))
        holes_px = holes_px[order]
    rays = np.column_stack([(holes_px[:, 0] - cx) / fx, (holes_px[:, 1] - cy) / fy, np.ones(len(holes_px))])
    s = -d_r / (rays @ n_r) if len(rays) else np.zeros(0)
    holes = rays * s[:, None]
    return dict(n_table=n_t, n_rim=n_r, d_rim=d_r, rim=rim, holes_px=holes_px, holes=holes,
                hole_px=hole_px, z_mean=z_mean, box=box, planes=plane_list,
                rim_rms_mm=float(np.sqrt(np.mean(dist[rim] ** 2)) * 1000))


def fixture_frame(holes_world, normal_world, origin, xaxis):
    z = normal_world / np.linalg.norm(normal_world)
    if z[2] < 0:
        z = -z
    x = holes_world[xaxis] - holes_world[origin]
    x -= (x @ z) * z
    x /= np.linalg.norm(x)
    return cc.make_T(np.column_stack([x, np.cross(z, x), z]), holes_world[origin])


def draw(bgr, result):
    out = bgr.copy()
    tint = out.copy()
    tint[result["rim"]] = (0, 200, 0)
    out = cv2.addWeighted(out, 0.6, tint, 0.4, 0)
    H, W = out.shape[:2]
    x0, y0, x1, y1 = result["box"]
    cv2.rectangle(out, (x0, y0), (x1, y1), (255, 255, 0), 2)
    for x in range(0, W, 200):
        cv2.putText(out, str(x), (x + 3, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.line(out, (x, 0), (x, 12), (255, 255, 255), 2)
    for y in range(0, H, 200):
        cv2.putText(out, str(y), (3, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.line(out, (0, y), (12, y), (255, 255, 255), 2)
    r = int(max(4, result["hole_px"]))
    for i, (u, v) in enumerate(result["holes_px"]):
        cv2.circle(out, (int(u), int(v)), r, (0, 0, 255), 2)
        cv2.putText(out, str(i), (int(u) + r + 4, int(v) - r), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", default="arm_b_wrist_camera")
    parser.add_argument("--frames", type=int, default=15)
    parser.add_argument("--roi", type=float, default=0.6, help="central fraction of the image to search")
    parser.add_argument("--box", type=int, nargs=4, default=None, metavar=("X0", "Y0", "X1", "Y1"),
                        help="pixel box around the cover seat (read the numbers off scan_fixture.jpg)")
    parser.add_argument("--hole-mm", type=float, default=5.0, help="hole diameter on the rim")
    parser.add_argument("--min-height", type=float, default=0.02, help="rim must be this far above the table (m)")
    parser.add_argument("--origin", type=int, default=None)
    parser.add_argument("--xaxis", type=int, default=None)
    parser.add_argument("--name", default="place_fixture_coarse")
    args = parser.parse_args()

    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    config = cc.load_config()
    node = cc.make_camera_node([args.camera], "scan_fixture")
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
            time.sleep(0.05)
        if len(depths) < 3:
            raise RuntimeError("no depth images. Check: ros2 topic list | grep depth")
        with np.errstate(all="ignore"):
            import warnings; warnings.simplefilter("ignore", RuntimeWarning)
            depth = np.nanmedian(np.stack(depths), axis=0)
        if depth.shape != (info.height, info.width):
            raise RuntimeError(f"depth {depth.shape} and colour {(info.height, info.width)} sizes differ")
        bgr = cc.image_msg_to_bgr(node.latest(args.camera)[0])
        result = detect_fixture(depth, K, args.roi, args.min_height, hole_mm=args.hole_mm,
                                box=tuple(args.box) if args.box else None)

        R, t = T_world_opt[:3, :3], T_world_opt[:3, 3]
        holes_w = result["holes"] @ R.T + t
        n_w = R @ result["n_rim"]
        tilt_table = np.degrees(np.arccos(np.clip(abs(result["n_rim"] @ result["n_table"]), 0, 1)))
        os.makedirs(os.path.join(cc.FOLDER, "check"), exist_ok=True)
        path = os.path.join(cc.FOLDER, "check", "scan_fixture.jpg")
        cv2.imwrite(path, draw(bgr, result))
        print(f"flat faces in the box (height above table mm, points): {result['planes']} -> using the highest")
        print(f"rim plane: {result['rim'].sum()} px, RMS {result['rim_rms_mm']:.2f} mm, "
              f"{tilt_table:.1f} deg from the table, camera {result['z_mean']:.2f} m away")
        print(f"{len(holes_w)} holes (expected hole ~{result['hole_px']:.0f} px wide). Check {path}")
        for i, p in enumerate(holes_w):
            print(f"  hole {i}: world {np.round(p * 1000, 1).tolist()} mm")
        for i in range(len(holes_w)):
            for j in range(i + 1, len(holes_w)):
                print(f"  |{i}-{j}| {np.linalg.norm(holes_w[i] - holes_w[j]) * 1000:6.1f} mm", end="")
        print("\n  <- compare the hole distances with the cover (calipers) to check the scan")
        if args.origin is None or args.xaxis is None:
            print("Look at the image, then rerun with --origin I --xaxis J to save the frame.")
            return
        T = fixture_frame(holes_w, n_w, args.origin, args.xaxis)
        local = (holes_w - T[:3, 3]) @ T[:3, :3] * 1000
        cc.save_result(args.name, config["world_frame"], args.name, T,
                       {"method": f"scan_{args.camera}", "holes": len(holes_w),
                        "rim_rms_mm": round(result["rim_rms_mm"], 3)})
        points = {f"hole_{i}": [round(float(v), 2) for v in p] for i, p in enumerate(local)}
        with open(os.path.join(cc.FOLDER, "fixture_points.yaml"), "w") as f:
            f.write("# from scan_fixture.py: hole centres in the fixture frame (mm). Touch them in this order.\n")
            yaml.safe_dump({"frame": "place_fixture", "points": points}, f, sort_keys=False)
        print("saved frame + calibration/fixture_points.yaml:")
        for k_, p in points.items():
            print(f"  {k_}: {p}")
    finally:
        cc.shutdown(node)


if __name__ == "__main__":
    main()
