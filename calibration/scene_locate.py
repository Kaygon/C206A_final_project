#!/usr/bin/env python3
"""Find the engine and the cover on the table from one fixed overview-camera capture (no ML, read only).

  python3 calibration/capture_view.py --camera overview_camera --name overview
  python3 calibration/scene_locate.py calibration/captures/overview_XXXX

Depth only: fit the table plane, take everything sticking up from it, split into blobs, then
  cover  = thin blob (top 6-30 mm above the table), footprint ~98 x 74 mm
  engine = tall blob (> 80 mm), footprint 120-400 mm
Prints every blob (so the thresholds can be tuned) and writes scene.yaml + scene.jpg into the capture.
The positions are coarse (overview camera ~1 m away, ~1 cm). They are only used to move the
arm_b wrist camera above each object, where the precise tools (fixture_match, SAM3) take over.
"""
import argparse
import os

import cv2
import numpy as np
import yaml

from cover_heading import heading_xy
from cover_template import back_project, load_capture, ransac_plane


def blobs_above_table(depth, K, T_world_opt, min_mm=5.0, max_mm=450.0, min_area_px=150):
    P = back_project(depth, np.asarray(K))
    valid = np.isfinite(depth) & (depth > 0.1) & (depth < 2.5)
    pts = P[valid]
    sample = pts[np.random.default_rng(1).choice(len(pts), min(len(pts), 60000), replace=False)]
    n, d = ransac_plane(sample, threshold=0.006, iterations=800)
    height = np.full(depth.shape, np.nan)
    height[valid] = (pts @ n + d) * 1000
    mask = (valid & (height > min_mm) & (height < max_mm)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    Pw = P @ T_world_opt[:3, :3].T + T_world_opt[:3, 3]
    table_z = float(np.median(Pw[valid & (np.abs(height) < 3)][:, 2]))
    out = []
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] < min_area_px:
            continue
        sel = labels == i
        h = height[sel]
        xy = Pw[sel][:, :2]
        rect = cv2.minAreaRect((xy * 1000).astype(np.float32))
        top = np.percentile(h, 95)
        upper = Pw[sel & (height > top - 25)][:, :2]  # the highest part (for the engine: around the seat)
        out.append({"label": i, "pixels": int(sel.sum()), "top_mm": float(top),
                    "top_center_xy_mm": [float(v) for v in np.median(upper, axis=0) * 1000],
                    "median_mm": float(np.median(h)), "center_xy_mm": [float(v) for v in rect[0]],
                    "size_mm": sorted([float(v) for v in rect[1]], reverse=True), "xy_m": xy})
    return out, labels, table_z


def classify(blobs):
    cover = [b for b in blobs if 6 <= b["top_mm"] <= 30 and 80 <= b["size_mm"][0] <= 125 and 55 <= b["size_mm"][1] <= 100]
    engine = [b for b in blobs if b["top_mm"] > 80 and 120 <= b["size_mm"][0] <= 400]
    pick = lambda c, ref: min(c, key=lambda b: abs(b["size_mm"][0] - ref)) if c else None
    return pick(cover, 98.0), pick(engine, 250.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("capture")
    args = parser.parse_args()
    meta, depth, bgr = load_capture(args.capture)
    T = np.array(meta["T_world_optical"])
    blobs, labels, table_z = blobs_above_table(depth, meta["K"], T)
    print(f"table plane at world z {table_z * 1000:.1f} mm; {len(blobs)} blobs above it:")
    for b in sorted(blobs, key=lambda b: -b["pixels"]):
        print(f"  blob {b['label']:3d}: {b['pixels']:6d} px, top {b['top_mm']:5.1f} mm, "
              f"footprint {b['size_mm'][0]:.0f} x {b['size_mm'][1]:.0f} mm, "
              f"centre world [{b['center_xy_mm'][0]:.0f}, {b['center_xy_mm'][1]:.0f}] mm")
    cover, engine = classify(blobs)
    result = {"table_z_mm": round(table_z * 1000, 1), "source": os.path.abspath(args.capture)}
    view = bgr.copy() if bgr is not None else np.zeros(depth.shape + (3,), np.uint8)
    for name, b, color in (("cover", cover, (0, 200, 0)), ("engine", engine, (0, 120, 255))):
        if b is None:
            print(f"{name}: NOT FOUND")
            continue
        entry = {"center_xy_mm": [round(v, 1) for v in (b["top_center_xy_mm"] if name == "engine" else b["center_xy_mm"])],
                 "top_mm": round(b["top_mm"], 1),
                 "size_mm": [round(v, 1) for v in b["size_mm"]]}
        if name == "cover":
            try:
                h = heading_xy(b["xy_m"])
                entry["round_end_axis_xy"] = [round(float(v), 4) for v in h["axis"]]
                entry["center_xy_mm"] = [round(float(v), 1) for v in h["center_mm"]]
            except ValueError:
                pass
        result[name] = entry
        print(f"{name}: centre world {entry['center_xy_mm']} mm, top {entry['top_mm']} mm above the table, "
              f"footprint {entry['size_mm'][0]:.0f} x {entry['size_mm'][1]:.0f} mm")
        view[labels == b["label"]] = (0.5 * view[labels == b["label"]] + np.array(color) * 0.5).astype(np.uint8)
    with open(os.path.join(args.capture, "scene.yaml"), "w") as f:
        yaml.safe_dump(result, f, sort_keys=False)
    cv2.imwrite(os.path.join(args.capture, "scene.jpg"), view)
    print(f"saved scene.yaml and scene.jpg (green = cover, orange = engine) in {args.capture}")


if __name__ == "__main__":
    main()
