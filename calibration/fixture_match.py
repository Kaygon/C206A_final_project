#!/usr/bin/env python3
"""Find the cover seat on the engine by matching the cover's shape (template) in a camera view.

  python3 calibration/fixture_match.py calibration/captures/engine_XXXX [--template calibration/cover_template.yaml]
                                        [--save]   # write place_fixture to camera_calibration.yaml

Why not depth planes: wrist-camera depth smooths the rim into the parts around it (fins, plate).
Here depth is only used for the table plane and the rim height. The position and rotation come
from the colour image:
  1. Table plane (RANSAC on depth). Engine blob = pixels > --engine-min-mm above the table.
  2. Ortho top view: the colour image re-projected onto a plane parallel to the table at the rim
     height, --res mm per pixel, so the template can be compared in mm without perspective.
  3. Edges (Canny) -> distance transform. Template = cover outline (shrunk by --shrink-mm, the depth
     outline is a bit too big) + its 4 holes, as points in mm.
  4. Chamfer matching: try every rotation (--step deg) and position, keep the lowest mean edge
     distance. The D shape has one round end, so the rotation is unique.
  5. Refine with the holes: find the dark round spot near each predicted hole, then a 2D rigid fit.
  6. Rim height = median height above the table along the matched outline (inside band); the ortho
     view is redone once at that height.
Height: depth puts the shiny rim ~5-10 mm low, so by default the rim z is taken from the earlier
touch-off (same table). x, y and rotation come from the camera.
Output: world -> place_fixture (origin = template centre on the rim face, x/y = template axes,
z = table normal up), the mean edge distance (mm, lower = better), hole fit residual, and
<capture>/match.jpg to check by eye.
"""
import argparse
import os
import sys

import cv2
import numpy as np
import yaml

FOLDER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, FOLDER)
from cover_template import back_project, load_capture, plane_basis, ransac_plane  # noqa: E402


def ortho(bgr, K, n, d, height_mm, box_mm, res):
    """Colour image re-projected onto the plane n.p + d = height (camera frame), as a top view.
    box_mm = (u0, v0, u1, v1) in plane coordinates. Returns image and a function plane(u,v)->3D."""
    e1, e2 = plane_basis(n)
    origin = n * (height_mm / 1000 - d)
    u0, v0, u1, v1 = box_mm
    us = np.arange(u0, u1, res)
    vs = np.arange(v0, v1, res)
    U, V = np.meshgrid(us, vs)
    P = origin + (U[..., None] * e1 + V[..., None] * e2) / 1000
    x = K[0, 0] * P[..., 0] / P[..., 2] + K[0, 2]
    y = K[1, 1] * P[..., 1] / P[..., 2] + K[1, 2]
    img = cv2.remap(bgr, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return img, (e1, e2, origin)


def template_points(tpl, shrink_mm, res):
    """Outline (shrunk inwards) sampled every res mm, and hole centres/diameters, in mm."""
    poly = np.array(tpl["outline_mm"], np.float32)
    lo = poly.min(axis=0) - 5
    size = np.ceil((poly.max(axis=0) - lo + 5) / 0.25).astype(int)
    mask = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(mask, [np.round((poly - lo) / 0.25).astype(np.int32)], 255)
    k = int(round(2 * shrink_mm / 0.25)) | 1
    if shrink_mm > 0:
        mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    contour = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    outline = contour[:, 0, :] * 0.25 + lo
    step = max(1, int(round(res / 0.25)))
    outline = outline[::step]
    tang = np.roll(outline, -2, axis=0) - np.roll(outline, 2, axis=0)
    outline_normal = np.arctan2(tang[:, 1], tang[:, 0]) + np.pi / 2
    holes = [(np.array(h["xy_mm"]), h["diameter_mm"]) for h in tpl["holes"] if h["diameter_mm"] >= 3.5]
    hole_pts, hole_normal = [], []
    for c, _ in holes:
        a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        r = 2.75  # nominal M5 clearance radius in mm: matches the hole edge, not the noisy measured size
        hole_pts.append(c + r * np.column_stack([np.cos(a), np.sin(a)]))
        hole_normal.append(a)
    hole_pts = np.vstack(hole_pts) if hole_pts else np.zeros((0, 2))
    normals = np.concatenate([outline_normal, np.concatenate(hole_normal) if hole_normal else []])
    return outline, holes, hole_pts, normals


def rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def chamfer_search(dist, pts, weights, res, angles):
    """For each angle, matchTemplate of the rasterised template against the distance map.
    Returns best (score_mm, theta, centre_px)."""
    best = (np.inf, 0, None)
    H, W = dist.shape
    for th in angles:
        q = pts @ rot(th).T / res
        lo = np.floor(q.min(axis=0)).astype(int)
        hi = np.ceil(q.max(axis=0)).astype(int)
        tw, thh = hi - lo + 1
        if tw >= W or thh >= H:
            continue
        templ = np.zeros((thh, tw), np.float32)
        idx = np.round(q - lo).astype(int)
        np.add.at(templ, (idx[:, 1], idx[:, 0]), weights)
        score = cv2.matchTemplate(dist, templ, cv2.TM_CCORR) / weights.sum()
        _, _, mn_loc, _ = cv2.minMaxLoc(score)
        mn = score[mn_loc[1], mn_loc[0]]
        if mn < best[0]:
            centre = np.array(mn_loc) - lo  # template origin (0,0) in ortho pixels
            best = (mn, th, centre.astype(float))
    return (best[0] * res, best[1], best[2])


NBINS = 8  # edge-direction bins over 180 deg (22.5 deg each)


def direction_maps(gray_blur, edges, clip_px):
    """Distance maps per edge-direction bin. Bin b holds edges whose normal is within one bin of b,
    so a template edge only counts as matched by an image edge running the same way."""
    gx = cv2.Sobel(gray_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_blur, cv2.CV_32F, 0, 1, ksize=3)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    b_img = np.floor(ang / (np.pi / NBINS)).astype(int) % NBINS
    maps = []
    for b in range(NBINS):
        near = (np.abs(((b_img - b) + NBINS // 2) % NBINS - NBINS // 2) <= 1)
        m = ((edges > 0) & near).astype(np.uint8) * 255
        dmap = cv2.distanceTransform(255 - m, cv2.DIST_L2, 3).astype(np.float32)
        maps.append(np.minimum(dmap, clip_px))
    return maps


def chamfer_search_dir(maps, pts, normals, weights, res, angles):
    """Directional chamfer: each template point is scored on the distance map of its own edge
    direction (after rotation). Returns best (score_mm, theta, centre_px)."""
    best = (np.inf, 0, None)
    H, W = maps[0].shape
    for th in angles:
        q = pts @ rot(th).T / res
        lo = np.floor(q.min(axis=0)).astype(int)
        hi = np.ceil(q.max(axis=0)).astype(int)
        tw, thh = hi - lo + 1
        if tw >= W or thh >= H:
            continue
        idx = np.round(q - lo).astype(int)
        bins = np.floor(np.mod(normals + th, np.pi) / (np.pi / NBINS)).astype(int) % NBINS
        total = None
        for b in np.unique(bins):
            sel = bins == b
            templ = np.zeros((thh, tw), np.float32)
            np.add.at(templ, (idx[sel, 1], idx[sel, 0]), weights[sel])
            r = cv2.matchTemplate(maps[b], templ, cv2.TM_CCORR)
            total = r if total is None else total + r
        score = total / weights.sum()
        _, _, mn_loc, _ = cv2.minMaxLoc(score)
        mn = score[mn_loc[1], mn_loc[0]]
        if mn < best[0]:
            best = (mn, th, (np.array(mn_loc) - lo).astype(float))
    return (best[0] * res, best[1], best[2])


QUICK_OK_MM = 1.0  # good matches score 0.62-0.79 mm (15 captures): above this the full search runs as well


def score_near(maps, pts, normals, weights, res, th, centre, reach):
    """chamfer_search_dir's score for one rotation, only for template origins within `reach` px of `centre`.
    Returns (score_px, origin px)."""
    H, W = maps[0].shape
    q = pts @ rot(th).T / res
    lo = np.floor(q.min(axis=0)).astype(int)
    idx = np.round(q - lo).astype(int)
    size = idx.max(axis=0) + 1
    first = np.round(centre).astype(int) + lo
    x = np.arange(max(first[0] - reach, 0), min(first[0] + reach, W - size[0]) + 1)
    y = np.arange(max(first[1] - reach, 0), min(first[1] + reach, H - size[1]) + 1)
    if not len(x) or not len(y):
        return np.inf, None
    bins = np.floor(np.mod(normals + th, np.pi) / (np.pi / NBINS)).astype(int) % NBINS
    total = np.zeros((len(y), len(x)))
    for b in np.unique(bins):
        i = idx[bins == b]
        rows = (y[:, None] + i[:, 1])[:, None, :]
        cols = (x[:, None] + i[:, 0])[None, :, :]
        total += maps[b][rows, cols] @ weights[bins == b]
    k = np.unravel_index(np.argmin(total), total.shape)
    return total[k] / weights.sum(), np.array([x[k[1]], y[k[0]]], float) - lo


def quick_search(maps, pts, normals, weights, res, step_deg, keep=16):
    """The same search as chamfer_search_dir over the whole picture, ~20x less work: every rotation (6 deg apart) at a
    quarter of the resolution, then only around the `keep` best places at half and at full resolution.
    Returns (score_mm, theta, centre_px) like chamfer_search_dir."""
    half = [cv2.resize(m, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) * .5 for m in maps]
    tiny = [cv2.resize(m, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) * .5 for m in half]
    H, W = tiny[0].shape
    found = []
    for th in np.radians(np.arange(0, 360, 6.)):
        q = pts @ rot(th).T / (4 * res)
        lo = np.floor(q.min(axis=0)).astype(int)
        idx = np.round(q - lo).astype(int)
        tw, thh = idx.max(axis=0) + 1
        if tw >= W or thh >= H:
            continue
        bins = np.floor(np.mod(normals + th, np.pi) / (np.pi / NBINS)).astype(int) % NBINS
        total = 0.
        for b in np.unique(bins):
            sel = bins == b
            templ = np.zeros((thh, tw), np.float32)
            np.add.at(templ, (idx[sel, 1], idx[sel, 0]), weights[sel])
            total = total + cv2.matchTemplate(tiny[b], templ, cv2.TM_CCORR)
        for _ in range(3):  # the best three places for this rotation
            _, _, loc, _ = cv2.minMaxLoc(total)
            if not np.isfinite(total[loc[1], loc[0]]):
                break
            found.append((float(total[loc[1], loc[0]]), th, np.array(loc, float) - lo))
            total[max(loc[1] - 4, 0):loc[1] + 5, max(loc[0] - 4, 0):loc[0] + 5] = np.inf
    best = []
    for _, th0, c in sorted(found, key=lambda f: f[0])[:keep]:
        tries = [(*score_near(half, pts, normals, weights, 2 * res, th0 + d, 2 * c, 5), th0 + d)
                 for d in np.radians((-4., -2., 0., 2., 4.))]
        best.append(min(tries, key=lambda t: t[0]))
    best = [b for b in sorted(best, key=lambda t: t[0])[:3] if b[1] is not None]
    out = (np.inf, 0., None)
    for _, c, th0 in best:
        for th in th0 + np.radians(np.arange(-3., 3.001, step_deg / 8)):
            score, centre = score_near(maps, pts, normals, weights, res, th, 2 * c, 5)
            if score * res < out[0]:
                out = (float(score * res), float(th), centre)
    return out


def find_holes(gray, pred_px, res, search_mm=4.0):
    """Darkest round spot near each predicted hole centre (blurred minimum, then centroid)."""
    found = []
    r = int(search_mm / res)
    blur = cv2.GaussianBlur(gray, (0, 0), 1.0 / res)
    for p in pred_px:
        x, y = int(round(p[0])), int(round(p[1]))
        y0, y1, x0, x1 = max(0, y - r), y + r + 1, max(0, x - r), x + r + 1
        win = blur[y0:y1, x0:x1].astype(np.float32)
        if win.size == 0:
            found.append(None)
            continue
        _, _, mn, _ = cv2.minMaxLoc(win)
        thr = win.min() + 0.5 * (np.median(win) - win.min())
        m = (win <= thr).astype(np.uint8)
        _, lab, _, cents = cv2.connectedComponentsWithStats(m)
        k = lab[mn[1], mn[0]]
        c = cents[k] if k > 0 else np.array(mn, float)
        found.append(np.array([x0 + c[0], y0 + c[1]]))
    return found


def rigid2d(a, b):
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    R = (U @ Vt).T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = (U @ Vt).T
    return R, cb - R @ ca


def match(meta, depth, bgr, tpl, args):
    K = np.array(meta["K"])
    P = back_project(depth, K)
    valid = np.isfinite(depth)
    pts = P[valid]
    # fit the table only on points near the known table height in world, so a big engine top in view
    # (camera close above it) cannot be taken for the table
    T_wo = np.array(meta["T_world_optical"])
    zw = pts @ T_wo[2, :3] + T_wo[2, 3]
    near = pts[np.abs(zw - args.table_z) < 0.02]
    if len(near) < 2000:
        raise SystemExit(f"too little table in view ({len(near)} points near z {args.table_z * 1000:.0f} mm): "
                         "raise the camera (look_at_cover --height 0.40) or check the table height")
    sample = near[np.random.default_rng(1).choice(len(near), min(len(near), 40000), replace=False)]
    n, d = ransac_plane(sample)
    height = np.full(depth.shape, np.nan)
    height[valid] = (pts @ n + d) * 1000
    e1, e2 = plane_basis(n)

    # engine blob: biggest high region, keep the ones near the image centre (not the gripper fingers)
    high = (np.nan_to_num(height) > args.engine_min_mm).astype(np.uint8)
    high = cv2.morphologyEx(high, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    count, labels, stats, cents = cv2.connectedComponentsWithStats(high)
    h_img, w_img = depth.shape
    best_k, best_s = None, -1
    for k in range(1, count):
        dist_c = np.linalg.norm((cents[k] - [w_img / 2, h_img / 2]) / [w_img, h_img])
        s = stats[k, cv2.CC_STAT_AREA] * (1 - min(dist_c, 0.9))
        if stats[k, cv2.CC_STAT_AREA] > 500:  # prefer a blob whose top is at seat height (rim ~100 mm)
            top = float(np.percentile(height[labels == k], args.rim_percentile))
            if not 80 <= top <= 130:
                s *= 0.05
        if s > best_s:
            best_k, best_s = k, s
    blob = labels == best_k
    rim_h = float(np.percentile(height[blob], args.rim_percentile)) if args.rim_mm is None else args.rim_mm
    if args.rim_mm is None and not 80 <= rim_h <= 125:  # every good match today: rim 99-107 mm above the table
        print(f"  rim guess {rim_h:.0f} mm above the table is not the seat (wrong blob or table); using 103 mm")
        rim_h = 103.0
    bp = P[blob]
    uv = np.column_stack([bp @ e1, bp @ e2]) * 1000
    box = (*(uv.min(axis=0) - 20), *(uv.max(axis=0) + 20))

    outline, holes, hole_pts, normals = template_points(tpl, args.shrink_mm, args.res)
    tpts = np.vstack([outline, hole_pts])
    weights = np.concatenate([np.ones(len(outline)), np.full(len(hole_pts), args.hole_weight)]).astype(np.float32)

    for it in range(2):
        img, (pe1, pe2, porigin) = ortho(bgr, K, n, d, rim_h, box, args.res)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        g = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
        blur = cv2.GaussianBlur(g, (0, 0), 0.6 / args.res)
        edges = cv2.Canny(blur, args.canny[0], args.canny[1])
        maps = direction_maps(blur, edges, args.clip_mm / args.res)
        fine = None if args.full_search else quick_search(maps, tpts, normals, weights, args.res, args.step)
        if fine is None or fine[2] is None or fine[0] > QUICK_OK_MM:  # not a clear match: look everywhere, slowly
            # coarse: half resolution, all rotations
            small = [cv2.resize(m, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) * 0.5 for m in maps]
            coarse = chamfer_search_dir(small, tpts, normals, weights, 2 * args.res,
                                        np.radians(np.arange(0, 360, args.step)))
            full = chamfer_search_dir(maps, tpts, normals, weights, args.res,
                                      coarse[1] + np.radians(np.arange(-args.step, args.step + 1e-9, args.step / 8)))
            if fine is None or fine[2] is None or full[0] < fine[0]:
                fine = full
        score, th, c_px = fine
        if c_px is None:
            raise SystemExit("no match: the engine rim is not fully in the picture. Move the camera above the engine "
                             "first: python -u -m tasks.look_at_cover --target engine --source overview --velocity 0.4 --execute")
        R = rot(th)
        t_mm = c_px * args.res  # template origin in ortho mm (relative to box corner)

        # refine with holes
        pred = [((R @ c) + t_mm) / args.res for c, _ in holes]
        found = find_holes(g, pred, args.res)
        ok = [i for i, f in enumerate(found) if f is not None]
        hole_res = None
        if len(ok) >= 3:
            a = np.array([holes[i][0] for i in ok])
            b = np.array([found[i] * args.res for i in ok])
            R2, t2 = rigid2d(a, b)
            res_mm = np.linalg.norm(a @ R2.T + t2 - b, axis=1)
            if np.max(res_mm) < args.max_hole_res and np.linalg.norm(t2 - t_mm) < 5:
                R, t_mm, hole_res = R2, t2, res_mm
        # rim height along the matched outline (a band 1-4 mm inside it)
        ring = (outline * (1 - 2.5 / np.linalg.norm(outline, axis=1, keepdims=True).clip(10)))
        ring_px = ((ring @ R.T) + t_mm) / args.res
        u = box[0] + ring_px[:, 0] * args.res
        v = box[1] + ring_px[:, 1] * args.res
        P3 = porigin + (u[:, None] * pe1 + v[:, None] * pe2) / 1000
        px = np.round(K[0, 0] * P3[:, 0] / P3[:, 2] + K[0, 2]).astype(int)
        py = np.round(K[1, 1] * P3[:, 1] / P3[:, 2] + K[1, 2]).astype(int)
        inside = (px >= 0) & (px < w_img) & (py >= 0) & (py < h_img)
        hs = height[py[inside], px[inside]]
        hs = hs[np.isfinite(hs)]
        new_h = float(np.median(hs)) if len(hs) else rim_h
        if not 80 <= new_h <= 125:  # the outline sampled something else: keep the seat height
            new_h = rim_h
        if args.rim_mm is not None or abs(new_h - rim_h) < 1.0:
            break
        rim_h = new_h

    # pose in camera frame, then world
    ax = R[:, 0]
    origin_uv = np.array([box[0], box[1]]) + t_mm
    c3 = porigin + (origin_uv[0] * pe1 + origin_uv[1] * pe2) / 1000
    x3 = ax[0] * pe1 + ax[1] * pe2
    y3 = np.cross(n, x3)
    T_opt = np.eye(4)
    T_opt[:3, :3] = np.column_stack([x3, y3, n])
    T_opt[:3, 3] = c3
    T_world = np.array(meta["T_world_optical"]) @ T_opt

    # debug image
    dbg = img.copy()
    dbg[edges > 0] = (0, 255, 255)
    q = ((outline @ R.T) + t_mm) / args.res
    cv2.polylines(dbg, [np.round(q).astype(np.int32)], True, (0, 255, 0), 1)
    for i, (c, dia) in enumerate(holes):
        p = ((R @ c) + t_mm) / args.res
        cv2.circle(dbg, tuple(np.round(p).astype(int)), int(dia / 2 / args.res), (0, 0, 255), 1)
        if found[i] is not None:
            cv2.drawMarker(dbg, tuple(np.round(found[i]).astype(int)), (255, 0, 255), cv2.MARKER_CROSS, 8, 1)
    o = t_mm / args.res
    cv2.arrowedLine(dbg, tuple(np.round(o).astype(int)), tuple(np.round(o + R[:, 0] * 30 / args.res).astype(int)), (0, 0, 255), 2)
    cv2.arrowedLine(dbg, tuple(np.round(o).astype(int)), tuple(np.round(o + R[:, 1] * 30 / args.res).astype(int)), (0, 200, 0), 2)
    return {"T_world": T_world, "score_mm": score, "theta_deg": np.degrees(np.arctan2(R[1, 0], R[0, 0])),
            "rim_mm": rim_h, "hole_res": hole_res, "debug": dbg}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("capture")
    parser.add_argument("--template", default=os.path.join(FOLDER, "cover_template.yaml"))
    parser.add_argument("--res", type=float, default=0.5, help="ortho resolution, mm per pixel")
    parser.add_argument("--step", type=float, default=2.0, help="coarse rotation step, deg")
    parser.add_argument("--full-search", action="store_true", help="the old slow search (also used by itself when the "
                        "quick one finds no clear match)")
    parser.add_argument("--shrink-mm", type=float, default=1.5, help="shrink the depth outline (it is a bit big)")
    parser.add_argument("--hole-weight", type=float, default=3.0)
    parser.add_argument("--clip-mm", type=float, default=6.0, help="cap on edge distance (robust to clutter)")
    parser.add_argument("--canny", type=int, nargs=2, default=[40, 120])
    parser.add_argument("--engine-min-mm", type=float, default=30.0)
    parser.add_argument("--table-z", type=float, default=0.082, help="table top in world (m)")
    parser.add_argument("--rim-percentile", type=float, default=75.0, help="first guess of rim height")
    parser.add_argument("--rim-mm", type=float, default=None, help="force the rim height above the table")
    parser.add_argument("--max-hole-res", type=float, default=2.0)
    parser.add_argument("--z-source", choices=["touch", "depth"], default="touch",
                        help="rim height from the touch-off (default) or from depth")
    parser.add_argument("--save", action="store_true", help="save as place_fixture in camera_calibration.yaml")
    parser.add_argument("--name", default="place_fixture")
    parser.add_argument("--max-save-mm", type=float, default=1.5,
                        help="--save refuses a match worse than this (mean edge distance); --force overrides")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    meta, depth, bgr = load_capture(args.capture)
    tpl = yaml.safe_load(open(args.template))
    r = match(meta, depth, bgr, tpl, args)
    T = r["T_world"]
    path = os.path.join(args.capture, "match.jpg")
    cv2.imwrite(path, r["debug"])
    print(f"match: mean edge distance {r['score_mm']:.2f} mm (lower = better, < ~1 good), "
          f"rotation {r['theta_deg']:.1f} deg, rim {r['rim_mm']:.1f} mm above the table")
    if r["hole_res"] is not None:
        print(f"holes: refined with {len(r['hole_res'])} holes, residual {np.round(r['hole_res'], 2).tolist()} mm")
    else:
        print("holes: not used (not found or inconsistent) -> outline only")

    # height: depth puts the rim ~5-10 mm too low on this shiny part, so by default take the rim
    # height (world z) from the touch-off, which stays valid while the engine sits on the same table
    cal = os.path.join(FOLDER, "camera_calibration.yaml")
    data = (yaml.safe_load(open(cal)) or {}) if os.path.exists(cal) else {}
    touch = data.get("place_fixture_touchoff")
    if touch is None and str(data.get(args.name, {}).get("method", "")).startswith("touch_off"):
        touch = data[args.name]
    depth_z = T[2, 3]
    if args.z_source == "touch":
        if touch is None:
            print("no touch-off rim height found -> using the depth height")
        else:
            T[2, 3] = touch["translation"][2]
            print(f"rim height: touch-off z {T[2, 3] * 1000:.1f} mm (depth said {depth_z * 1000:.1f} mm)")
    print(f"place_fixture (world): origin {np.round(T[:3, 3] * 1000, 1).tolist()} mm, "
          f"z axis {np.round(T[:3, 2], 3).tolist()}")
    holes_world = [(T @ np.array([*h["xy_mm"], 0.0, 1000.0]) / 1000)[:3] * 1000
                   for h in tpl["holes"] if h["diameter_mm"] >= 3.5]
    for i, h in enumerate(holes_world):
        print(f"  predicted hole {i}: world {np.round(h, 1).tolist()} mm")
    print(f"check {path}: green = template, red circles = template holes, magenta = dark spots found, yellow = edges")
    if args.save and r["score_mm"] > args.max_save_mm and not args.force:
        print(f"NOT SAVED: match {r['score_mm']:.2f} mm is worse than {args.max_save_mm} mm (a wrong match). "
              f"Check {path}; capture again with the whole seat in view and the cover off it.")
        raise SystemExit(2)
    if args.save:
        import calib_common as cc
        world = cc.load_config()["world_frame"]
        if touch is not None and "place_fixture_touchoff" not in data:
            Tt = np.eye(4)
            Tt[:3, :3] = cc.quat_to_matrix(*touch["rotation_xyzw"])
            Tt[:3, 3] = touch["translation"]
            cc.save_result("place_fixture_touchoff", world, "place_fixture_touchoff", Tt,
                           {"method": touch.get("method", "touch_off"), "note": "backup of the touch-off frame"})
        cc.save_result(args.name, world, args.name, T,
                       {"method": "fixture_match", "score_mm": round(float(r["score_mm"]), 3),
                        "z_source": args.z_source, "source": os.path.abspath(args.capture),
                        "holes_world_mm": [[round(float(v), 2) for v in h] for h in holes_world]})
        print(f"saved {args.name}. Re-launch publish_calib.launch.py; redo place_planner.py teach once "
              "(the camera frame has a different origin than the touch-off frame).")


if __name__ == "__main__":
    main()
