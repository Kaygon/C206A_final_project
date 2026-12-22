#!/usr/bin/env python3
"""Find the engine and the cover on the table with the fixed overview camera (no ML, no robot motion).

  python3 calibration/scene_locate.py --capture        # take a fresh overview picture, then locate
  python3 calibration/scene_locate.py                  # re-run on the newest overview_* capture
  python3 calibration/scene_locate.py calibration/captures/overview_XXXX

Needs cameras + publish_calib running for --capture. Arms out of the overview's view of the table.

How: depth is only used to say WHICH pixels stick up from the table (height above a fitted table plane).
WHERE they are comes from each pixel's camera ray hitting the known table height (--table-z, plus the
pixel's height). The overview camera sees the table at ~20 deg, where its depth is ~8 cm off but its
pixel rays agree with the calibration board to ~2 px (1-2 cm on the table).

  cover  = BRIGHT (silver on the black table) patch, ~98 x 74 mm, lying on the table (depth height
           -15..30 mm, the cover's own depth is often missing). Falls back to a thin depth blob.
  engine = blob 90-160 mm tall (real engine ~118), 150-600 mm long; its upper part is used
Writes scene.yaml + scene.jpg into the capture and calibration/scene_latest.yaml, which
tasks.look_at_cover reads (--target engine / cover) to move the wrist camera above each object.
"""
import argparse
import glob
import os
import re
import subprocess
import sys
import time

import cv2
import numpy as np
import yaml

from cover_template import back_project, load_capture, ransac_plane

HERE = os.path.dirname(os.path.abspath(__file__))
LATEST = os.path.join(HERE, "scene_latest.yaml")


def table_xy(depth, K, T, table_z, height_mm):
    """World xy of every pixel: its camera ray meets the plane z = table_z + its height."""
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    rays = np.dstack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((H, W))]) @ T[:3, :3].T
    o = T[:3, 3]
    z = table_z + np.clip(np.nan_to_num(height_mm), 0, 500) / 1000
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (z - o[2]) / rays[..., 2]
    return o[:2] + t[..., None] * rays[..., :2], t > 0


def table_plane(pts, T, table_z, band=0.04, max_tilt=5.0, window=0.15):
    """Table plane in the camera frame (n.p + d = 0, n towards the camera = up) and its tilt (deg).

    This camera's depth reads the table several cm LOW (about 8 cm at its viewing angle), so the table is
    looked for where the depth really puts it: the strongest horizontal layer within `window` of the calibrated
    table height. Only points within `band` of that layer are fitted, so a big flat thing at another height
    (a person, a board, an arm, the frame) cannot win the fit. Heights are then measured from that layer.
    If too few points are left or the fit is tilted more than max_tilt, the horizontal plane at that layer
    is used (printed)."""
    R, t = T[:3, :3], T[:3, 3]
    zw = pts @ R[2] + t[2]
    ref = table_z
    near_window = zw[np.abs(zw - table_z) < window]
    if len(near_window) > 3000:
        hist, edges = np.histogram(near_window, bins=60, range=(table_z - window, table_z + window))
        ref = float(edges[np.argmax(hist)] + window / 60)
        print(f"  table seen by depth at z {ref * 1000:.0f} mm (calibrated table z {table_z * 1000:.0f} mm; "
              f"this camera's depth reads low, heights are measured from where depth puts the table)")
        if abs(ref - table_z) > 0.12:
            print("  WARNING: depth puts the table more than 12 cm from the calibrated height, more than this camera's "
                  "usual depth error: was it bumped? Check /calib_check/overview_camera and redo the overview "
                  "calibration if the dots are off.")
    near = pts[np.abs(zw - ref) < band]
    known = (R[2].copy(), float(t[2] - ref))              # world z - ref, in camera coordinates
    if len(near) < 3000:
        print(f"  table fit: only {len(near)} depth points near the table layer; using the horizontal plane there")
        return known[0], known[1], 0.0, True
    n, d = ransac_plane(near[np.random.default_rng(1).choice(len(near), min(len(near), 60000), replace=False)],
                        threshold=0.006, iterations=800)
    if (R @ n)[2] < 0:
        n, d = -n, -d
    tilt = float(np.degrees(np.arccos(min(1.0, (R @ n)[2]))))
    if tilt > max_tilt:
        print(f"  table fit tilted {tilt:.1f} deg (something big in view?); using the horizontal plane at the table layer")
        return known[0], known[1], tilt, True
    return n, d, tilt, False


def find_blobs(depth, K, T, table_z, min_mm=5.0, max_mm=300.0, min_area_px=150):
    P = back_project(depth, K)
    valid = np.isfinite(depth) & (depth > 0.1) & (depth < 2.5)
    pts = P[valid]
    n, d, tilt, _ = table_plane(pts, T, table_z)
    height = np.full(depth.shape, np.nan)
    height[valid] = (pts @ n + d) * 1000
    XY, ahead = table_xy(depth, K, T, table_z, height)
    mask = (valid & ahead & (height > min_mm) & (height < max_mm)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = []
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] < min_area_px:
            continue
        sel = labels == i
        h = height[sel]
        xy = XY[sel]
        rect = cv2.minAreaRect((xy * 1000).astype(np.float32))
        top = float(np.percentile(h, 95))
        upper = XY[sel & (height > top - 40)]
        out.append({"label": i, "pixels": int(sel.sum()), "top_mm": top,
                    "upper_xy_mm": [float(v) for v in np.median(upper, axis=0) * 1000],
                    "center_xy_mm": [float(v) for v in np.median(xy, axis=0) * 1000],
                    "rect_center_mm": [float(v) for v in rect[0]],
                    "size_mm": sorted([float(v) for v in rect[1]], reverse=True)})
    return out, labels, tilt


def in_area(xy_mm, area):
    return area[0] <= xy_mm[0] <= area[1] and area[2] <= xy_mm[1] <= area[3]


def bright_cover(bgr, depth, K, T, table_z, area, near=None, engine_mask=None, previous=None):
    """Silver cover on the black table: bright, grey, cover-sized, lying on the table.

    Several cover-like patches are sorted out automatically: patches touching the engine (its shiny
    base / brackets) are dropped, then the one nearest the last saved cover (or the best size match) wins."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(float)
    sat = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1]
    XY, ahead = table_xy(depth, K, T, table_z + 0.007, np.zeros(depth.shape))
    xmm, ymm = XY[..., 0] * 1000, XY[..., 1] * 1000
    work = ahead & (xmm > area[0]) & (xmm < area[1]) & (ymm > area[2]) & (ymm < area[3])
    table_gray = float(np.median(gray[work]))
    mask = (work & (gray > table_gray + 45) & (sat < 70)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    P = back_project(depth, K)
    valid = np.isfinite(depth) & (depth > 0.1) & (depth < 2.5)
    pts = P[valid]
    n, d, _, _ = table_plane(pts, T, table_z)
    height = np.full(depth.shape, np.nan)
    height[valid] = (pts @ n + d) * 1000
    found = []
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] < 60:
            continue
        sel = labels == i
        rect = cv2.minAreaRect((XY[sel] * 1000).astype(np.float32))
        size = sorted(rect[1], reverse=True)
        h = float(np.nanmedian(height[sel])) if np.isfinite(height[sel]).any() else 0.0
        ok = 75 <= size[0] <= 135 and 45 <= size[1] <= 105 and -15 <= h <= 30
        near_engine = ok and engine_mask is not None and bool((engine_mask & sel).any())
        ok = ok and not near_engine
        print(f"  bright patch: {sel.sum():5d} px, {size[0]:.0f} x {size[1]:.0f} mm, height {h:5.1f} mm, "
              f"world [{rect[0][0]:.0f}, {rect[0][1]:.0f}] mm{'  <- cover-like' if ok else ''}{'  (touches the engine: ignored)' if near_engine else ''}")
        if ok:
            found.append({"label": i, "pixels": int(sel.sum()), "top_mm": max(h, 0.0) + 14.0,
                          "center_xy_mm": [float(rect[0][0]), float(rect[0][1])], "size_mm": [float(v) for v in size],
                          "contrast": float(gray[sel].mean() - table_gray), "mask": sel})
    if not found:
        return None
    if near is not None:
        return min(found, key=lambda b: np.hypot(b["center_xy_mm"][0] - near[0], b["center_xy_mm"][1] - near[1]))
    if len(found) > 1:
        names = "; ".join(f"[{b['center_xy_mm'][0]:.0f}, {b['center_xy_mm'][1]:.0f}]" for b in found)
        if previous is not None:
            pick = min(found, key=lambda b: np.hypot(b["center_xy_mm"][0] - previous[0], b["center_xy_mm"][1] - previous[1]))
            why = f"nearest the last cover [{previous[0]:.0f}, {previous[1]:.0f}]"
        else:
            pick = min(found, key=lambda b: abs(b["size_mm"][0] - 98) + abs(b["size_mm"][1] - 74))
            why = "closest to the cover size 98 x 74 mm"
        print(f"  several cover-like patches ({names}): took [{pick['center_xy_mm'][0]:.0f}, "
              f"{pick['center_xy_mm'][1]:.0f}], {why}. Wrong? give --cover-near X Y (mm)")
        return pick
    return found[0]


def classify(blobs, area):
    blobs = [b for b in blobs if in_area(b["center_xy_mm"], area)]
    # the real cover measured 107-110 x 78-79 mm, top 14-17 mm; 72 x 54 mm / 9 mm and 125 x 59 mm / 6 mm
    # (flat marks on the table) were taken for it and sent the arms to the wrong place
    cover = [b for b in blobs if 10 <= b["top_mm"] <= 30 and 85 <= b["size_mm"][0] <= 130 and 60 <= b["size_mm"][1] <= 100]
    engine = [b for b in blobs if 90 <= b["top_mm"] <= 160 and 150 <= b["size_mm"][0] <= 1300]  # engine top ~118 mm (blob may merge with clutter)
    cover = min(cover, key=lambda b: abs(b["size_mm"][0] - 98.0)) if cover else None
    engine = max(engine, key=lambda b: b["pixels"]) if engine else None
    return cover, engine


def capture(name="overview"):
    for k in range(2):
        out = subprocess.run([sys.executable, os.path.join(HERE, "capture_view.py"), "--camera", "overview_camera",
                              "--name", name], capture_output=True, text=True)
        print(out.stdout, end="")
        m = re.search(r"saved (\S+)", out.stdout)
        if m and out.returncode != 0 and "Traceback" not in out.stderr:
            # everything is written before "saved" is printed; the ZED/ROS teardown after it sometimes aborts (12/22)
            print(f"  (capture saved; the program then exited with {out.returncode} while shutting down: ignored)")
            break
        if m and out.returncode == 0:
            break
        print(out.stderr, end="")
        if k == 0:
            print("  overview capture did not work: once more", flush=True)
    else:
        raise SystemExit("overview capture failed (cameras + publish_calib running?)")
    return m.group(1).rstrip(":")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", help="overview capture (default: newest overview_* capture)")
    parser.add_argument("--capture", action="store_true", help="take a fresh overview picture first")
    parser.add_argument("--survey-output", help="isolated table scan while arm A may obscure the engine")
    parser.add_argument("--allow-no-cover", action="store_true",
                        help="tasks.handover: the cover is in a person's hand, so save the scene with the engine only")
    parser.add_argument("--table-z", type=float, default=0.082, help="table top in world (m); board samples say ~0.082")
    parser.add_argument("--cover-near", type=float, nargs=2, metavar=("X", "Y"),
                        help="if several bright cover-like patches: take the one nearest this world point (mm)")
    parser.add_argument("--area", type=float, nargs=4, default=[300, 1500, 150, 1550], metavar=("XMIN", "XMAX", "YMIN", "YMAX"),
                        help="only look for the cover and engine inside this world box (mm): the arms' work area")
    args = parser.parse_args()
    if args.capture:
        folder = capture("survey" if args.survey_output else "overview")
    elif args.folder:
        folder = args.folder
    else:
        found = sorted(glob.glob(os.path.join(HERE, "captures", "overview_*")), key=os.path.getmtime)
        if not found:
            raise SystemExit("no overview capture yet: use --capture")
        folder = found[-1]
    meta, depth, bgr = load_capture(folder)
    K, T = np.array(meta["K"]), np.array(meta["T_world_optical"])
    blobs, labels, tilt = find_blobs(depth, K, T, args.table_z)
    print(f"{folder}\ntable plane tilt {tilt:.1f} deg (from depth); {len(blobs)} things above it:")
    for b in sorted(blobs, key=lambda b: -b["pixels"]):
        print(f"  blob {b['label']:3d}: {b['pixels']:6d} px, top {b['top_mm']:5.1f} mm, "
              f"footprint {b['size_mm'][0]:.0f} x {b['size_mm'][1]:.0f} mm, "
              f"centre world [{b['center_xy_mm'][0]:.0f}, {b['center_xy_mm'][1]:.0f}] mm")
    cover, engine = classify(blobs, args.area)
    if engine is not None and engine["size_mm"][0] > 600:  # merged with arm B / the frame / cables: too big
        engine = None
    if engine is None:
        # the engine touches something taller in the picture (arm B hanging over it, the robot base, cables), so
        # it is part of a bigger blob: look again only at its top layer (85-165 mm above the table)
        top_blobs, top_labels, _ = find_blobs(depth, K, T, args.table_z, min_mm=85.0, max_mm=165.0, min_area_px=1500)
        engine = classify([b for b in top_blobs if b["size_mm"][0] <= 700], args.area)[1]
        if engine is not None:
            engine["mask"] = top_labels == engine["label"]
            print(f"  engine found in its top layer only (it touches a taller object in the overview picture)")
    engine_mask = None
    if engine is not None:  # engine pixels grown by ~25 px (~6 cm at the overview distance)
        engine_mask = cv2.dilate((engine["mask"] if "mask" in engine else labels == engine["label"]).astype(np.uint8),
                                  np.ones((51, 51), np.uint8)) > 0
    previous = None
    if os.path.exists(LATEST):
        try:
            previous = yaml.safe_load(open(LATEST))["cover"]["xy_mm"]
        except Exception:
            previous = None
    bright = (bright_cover(bgr, depth, K, T, args.table_z, args.area, args.cover_near, engine_mask, previous)
              if bgr is not None else None)
    if bright == "ambiguous":
        cover = None
    elif bright is not None:
        cover = bright
    result = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "stamp": time.time(),
              "source": os.path.abspath(folder), "table_z_mm": round(args.table_z * 1000, 1)}
    view = bgr.copy() if bgr is not None else np.zeros(depth.shape + (3,), np.uint8)
    for name, b, color in (("cover", cover, (0, 200, 0)), ("engine", engine, (0, 120, 255))):
        if b is None:
            print(f"{name}: NOT FOUND")
            continue
        xy = b["upper_xy_mm"] if name == "engine" else b["center_xy_mm"]
        result[name] = {"xy_mm": [round(v, 1) for v in xy],
                        "top_z_mm": round(args.table_z * 1000 + b["top_mm"], 1),
                        "height_mm": round(b["top_mm"], 1),
                        "size_mm": [round(v, 1) for v in b["size_mm"]]}
        print(f"{name}: world x {xy[0]:.0f} y {xy[1]:.0f} mm, top {b['top_mm']:.0f} mm above the table, "
              f"footprint {b['size_mm'][0]:.0f} x {b['size_mm'][1]:.0f} mm")
        sel = b["mask"] if "mask" in b else labels == b["label"]
        view[sel] = (0.5 * view[sel] + np.array(color) * 0.5).astype(np.uint8)
    with open(os.path.join(folder, "scene.yaml"), "w") as f:
        yaml.safe_dump(result, f, sort_keys=False)
    cv2.imwrite(os.path.join(folder, "scene.jpg"), view)
    if args.survey_output:
        # Never replace the scene used for the engine checks with an obstructed view.
        with open(args.survey_output, "x") as f:
            yaml.safe_dump(result, f, sort_keys=False)
        return
    if cover is None and not (args.allow_no_cover and engine is not None):
        print(f"NOT saved as the latest scene (no cover). Check {folder}/scene.jpg")
        sys.exit(1)
    if cover is None:
        print("  (no cover on the table: fine for a handover, the cover comes from a hand)")
    if engine is None:
        print("  (no engine in this scan: fine for picking; the place uses the matched seat)")
    with open(LATEST, "w") as f:
        yaml.safe_dump(result, f, sort_keys=False)
    print(f"saved {LATEST}\ncheck {folder}/scene.jpg (green = cover, orange = engine)")


if __name__ == "__main__":
    main()
