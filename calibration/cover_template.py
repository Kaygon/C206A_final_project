#!/usr/bin/env python3
"""Measure the cover automatically from one capture and save its shape as a template (no calipers).

Input: a capture of the cover lying on the table (capture_view.py --name cover), camera looking down.
Optional: a SAM3 mask (png, white = cover, same size as rgb.png) to pick the right object.

  python3 calibration/cover_template.py calibration/captures/cover_XXXX [--mask mask.png]

Algorithm (depth only, no learning):
  1. Back-project depth to 3D, fit the table plane with RANSAC.
  2. Height of every pixel above the table. The cover = connected blob between --min-mm and --max-mm
     (or the SAM3 mask, if given).
  3. Project the cover points onto the table plane -> top view in mm, rasterised at --res mm/px.
  4. Outline = outer contour. Holes = empty regions inside the outline (depth sees through them).
  5. Template frame: origin = area centroid, x = long axis, z = up. The x sign is fixed by the shape's
     skew (for the D-shaped cover, +x points to the round end), so it is the same every time.

Saves <capture>/template.yaml (outline, holes, size, thickness, all in mm) and template.png / overlay.jpg.
Also saved as calibration/cover_template.yaml (the one the place matcher uses).
"""
import argparse
import os

import cv2
import numpy as np
import yaml

FOLDER = os.path.dirname(os.path.abspath(__file__))


def load_capture(folder):
    meta = yaml.safe_load(open(os.path.join(folder, "meta.yaml")))
    depth = np.load(os.path.join(folder, "depth.npy"))
    bgr = cv2.imread(os.path.join(folder, "rgb.png"))
    return meta, depth, bgr


def back_project(depth, K):
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = depth
    x = (u - K[0][2]) * z / K[0][0]
    y = (v - K[1][2]) * z / K[1][1]
    return np.dstack([x, y, z])  # optical frame, metres


def ransac_plane(points, threshold=0.003, iterations=600, seed=0):
    """Largest plane. Returns unit normal n (pointing to the camera) and d with n.p + d = 0."""
    rng = np.random.default_rng(seed)
    best, best_count = None, -1
    for _ in range(iterations):
        p = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        d = -n @ p[0]
        count = np.sum(np.abs(points @ n + d) < threshold)
        if count > best_count:
            best, best_count = (n, d), count
    n, d = best
    inliers = points[np.abs(points @ n + d) < threshold]
    center = inliers.mean(axis=0)
    n = np.linalg.svd(inliers - center, full_matrices=False)[2][-1]
    d = -n @ center
    if d < 0:  # camera (origin) on the positive side -> heights positive towards the camera
        n, d = -n, -d
    return n, d


def plane_basis(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def measure(depth, K, mask=None, min_mm=4.0, max_mm=40.0, res_mm=0.5, min_hole_mm=2.0):
    P = back_project(depth, K)
    valid = np.isfinite(depth)
    pts = P[valid]
    sample = pts[np.random.default_rng(1).choice(len(pts), min(len(pts), 40000), replace=False)]
    n, d = ransac_plane(sample)
    height = np.full(depth.shape, np.nan)
    height[valid] = (pts @ n + d) * 1000  # mm above the table

    blob = valid & (height > min_mm) & (height < max_mm)
    if mask is not None:
        blob &= mask
    blob = cv2.morphologyEx(blob.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(blob)
    if count < 2:
        raise RuntimeError("nothing above the table. Check --min-mm/--max-mm or the camera view")
    keep = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    blob = labels == keep

    # top view: project onto the table plane, in mm
    e1, e2 = plane_basis(n)
    obj = P[blob]
    top_h = np.median(height[blob])
    uv = np.column_stack([obj @ e1, obj @ e2]) * 1000
    lo = uv.min(axis=0) - 10
    grid_px = np.floor((uv - lo) / res_mm).astype(int)
    size = grid_px.max(axis=0) + 10
    grid = np.zeros((size[1], size[0]), np.uint8)
    grid[grid_px[:, 1], grid_px[:, 0]] = 255
    k = max(3, int(round(1.5 / res_mm)) | 1)  # close gaps between sparse projected pixels
    grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))

    contours, _ = cv2.findContours(grid, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    outer = max(contours, key=cv2.contourArea)
    filled = np.zeros_like(grid)
    cv2.drawContours(filled, [outer], -1, 255, -1)
    inside_empty = cv2.subtract(filled, grid)
    inside_empty = cv2.morphologyEx(inside_empty, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    hole_count, _, hole_stats, hole_centers = cv2.connectedComponentsWithStats(inside_empty)
    holes = []
    for i in range(1, hole_count):
        area_mm2 = hole_stats[i, cv2.CC_STAT_AREA] * res_mm ** 2
        dia = 2 * np.sqrt(area_mm2 / np.pi)
        if dia >= min_hole_mm:
            holes.append((hole_centers[i] * res_mm + lo, dia))

    # template frame from the filled outline (area moments)
    ys, xs = np.nonzero(filled)
    area_pts = np.column_stack([xs, ys]) * res_mm + lo
    centroid = area_pts.mean(axis=0)
    cov = np.cov((area_pts - centroid).T)
    evals, evecs = np.linalg.eigh(cov)
    ax = evecs[:, 1]
    if np.mean(((area_pts - centroid) @ ax) ** 3) < 0:  # fix the sign by the skew (D cover: round end +x)
        ax = -ax
    ay = np.array([-ax[1], ax[0]])  # z = table normal (up) -> right-handed in the plane basis

    def to_t(p):
        q = np.asarray(p) - centroid
        return np.column_stack([q @ ax, q @ ay])

    outline_mm = to_t(outer[:, 0, :] * res_mm + lo)
    approx = cv2.approxPolyDP(outline_mm.astype(np.float32).reshape(-1, 1, 2), 0.5, True)[:, 0, :]
    holes_t = [(to_t([c])[0], dia) for c, dia in holes]
    holes_t.sort(key=lambda h: np.arctan2(h[0][1], h[0][0]))
    rect = cv2.minAreaRect(outline_mm.astype(np.float32))

    # pose of the template in the camera (optical) frame
    c3 = (centroid[0] * e1 + centroid[1] * e2) / 1000 - n * d  # on the table plane
    c3 = c3 + n * (top_h / 1000)  # on the top face
    x3 = (ax[0] * e1 + ax[1] * e2)
    y3 = np.cross(n, x3)
    T_opt_template = np.eye(4)
    T_opt_template[:3, :3] = np.column_stack([x3, y3, n])
    T_opt_template[:3, 3] = c3

    return {
        "length_mm": float(max(rect[1])), "width_mm": float(min(rect[1])), "thickness_mm": float(top_h),
        "area_mm2": float(np.sum(filled > 0) * res_mm ** 2),
        "outline_mm": approx.round(2).tolist(),
        "holes": [{"xy_mm": c.round(2).tolist(), "diameter_mm": round(float(dia), 2)} for c, dia in holes_t],
        "T_opt_template": T_opt_template, "blob": blob, "grid": grid, "filled": filled,
        "table_normal": n, "res_mm": res_mm,
    }


def draw_template(result, scale=4):
    pts = np.array(result["outline_mm"])
    lo = pts.min(axis=0) - 10
    size = ((pts.max(axis=0) - lo + 10) * scale).astype(int)
    img = np.full((size[1], size[0], 3), 255, np.uint8)
    to_px = lambda p: tuple(int(v) for v in ((np.asarray(p) - lo) * scale))
    cv2.polylines(img, [np.array([to_px(p) for p in pts])], True, (0, 0, 0), 2)
    for i, h in enumerate(result["holes"]):
        cv2.circle(img, to_px(h["xy_mm"]), int(h["diameter_mm"] / 2 * scale), (0, 0, 255), 2)
        cv2.putText(img, str(i), to_px(np.array(h["xy_mm"]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.arrowedLine(img, to_px([0, 0]), to_px([25, 0]), (0, 0, 255), 2)
    cv2.arrowedLine(img, to_px([0, 0]), to_px([0, 25]), (0, 160, 0), 2)
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("capture")
    parser.add_argument("--mask", default=None, help="SAM3 mask png (white = cover), optional")
    parser.add_argument("--min-mm", type=float, default=4.0, help="cover must be this high above the table")
    parser.add_argument("--max-mm", type=float, default=40.0)
    parser.add_argument("--res", type=float, default=0.5, help="top-view resolution, mm per pixel")
    args = parser.parse_args()

    meta, depth, bgr = load_capture(args.capture)
    mask = None
    if args.mask:
        m = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(m, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
    r = measure(depth, np.array(meta["K"]), mask, args.min_mm, args.max_mm, args.res)

    T_world = np.array(meta["T_world_optical"]) @ r["T_opt_template"]
    out = {k: r[k] for k in ("length_mm", "width_mm", "thickness_mm", "area_mm2", "outline_mm", "holes")}
    out["frame"] = "origin = area centroid on the top face, x = long axis (sign fixed by shape skew), z = up"
    out["T_world_cover_at_capture"] = np.round(T_world, 6).tolist()
    out["source"] = os.path.abspath(args.capture)
    for path in (os.path.join(args.capture, "template.yaml"), os.path.join(FOLDER, "cover_template.yaml")):
        with open(path, "w") as f:
            yaml.safe_dump(out, f, sort_keys=False)
    cv2.imwrite(os.path.join(args.capture, "template.png"), draw_template(out))
    overlay = bgr.copy()
    overlay[r["blob"]] = (0.5 * overlay[r["blob"]] + [0, 127, 0]).astype(np.uint8)
    cv2.imwrite(os.path.join(args.capture, "overlay.jpg"), overlay)

    print(f"cover: {out['length_mm']:.1f} x {out['width_mm']:.1f} mm, thickness {out['thickness_mm']:.1f} mm, "
          f"area {out['area_mm2']:.0f} mm2, {len(out['holes'])} holes")
    for i, h in enumerate(out["holes"]):
        print(f"  hole {i}: {h['xy_mm']} mm, diameter {h['diameter_mm']} mm")
    xy = [np.array(h["xy_mm"]) for h in out["holes"]]
    if len(xy) > 1:
        print("  hole distances: " + "  ".join(
            f"{i}-{j} {np.linalg.norm(xy[i] - xy[j]):.1f}" for i in range(len(xy)) for j in range(i + 1, len(xy))))
    print(f"saved template.yaml / template.png / overlay.jpg in {args.capture} and calibration/cover_template.yaml")


if __name__ == "__main__":
    main()
