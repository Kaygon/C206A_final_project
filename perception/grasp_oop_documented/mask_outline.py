"""Cover points from SAM3's outline instead of the depth points alone (no ROS, numpy + OpenCV).

Why: on the silver cover, reflected light leaves holes in the depth (no 3D point there), most often on
one side. The grasp used the mean and the convex hull of the depth points, so a hole pulled the centre
away from the shiny patch and could cut a corner off the outline. SAM3's mask comes from the colour image
and has no such holes.

How:
  1. fit the cover's top plane to the depth points that ARE there (RANSAC + SVD, top surface only)
  2. keep SAM3's largest mask region and fill its holes (mounting holes, glare, the jaw-side shadow)
  3. intersect every mask pixel's camera ray with that plane
-> a dense, evenly spaced set of top-surface points covering the whole outline, glare spots included.

Frames: the points are in the cloud frame arm_b_wrist_camera_left_camera_frame (x forward, y left, z up);
P is the 3x4 projection of the optical frame, optical = (-y, -z, x) (same as sam3_live_grasp.filter_cloud).

  pts, info = mask_surface_points(mask, P, object_xyz)
"""
import cv2
import numpy as np


def cloud_to_optical(p):
    p = np.asarray(p, float)
    return np.column_stack([-p[:, 1], -p[:, 2], p[:, 0]])


def optical_to_cloud(o):
    o = np.asarray(o, float)
    return np.column_stack([o[:, 2], -o[:, 0], -o[:, 1]])


def fit_top_plane(points, tol_m=0.002, iterations=300, seed=0):
    """Dominant plane of the cover points (optical frame, metres): RANSAC, then SVD on the inliers.
    Returns (n, d, inlier mask) with n.p + d = 0 and n pointing towards the camera."""
    p = np.asarray(points, float)
    p = p[np.isfinite(p).all(axis=1)]
    if len(p) < 30:
        raise ValueError(f'too few depth points for the top plane ({len(p)})')
    rng = np.random.default_rng(seed)
    sub = p[rng.choice(len(p), 3000, replace=False)] if len(p) > 3000 else p
    best, count = None, 0
    for _ in range(iterations):
        a, b, c = sub[rng.choice(len(sub), 3, replace=False)]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln < 1e-12:
            continue
        n /= ln
        k = int((np.abs(sub @ n - n @ a) < tol_m).sum())
        if k > count:
            best, count = (n, -n @ a), k
    if best is None:
        raise ValueError('top plane: RANSAC failed')
    n, d = best
    for _ in range(3):
        sel = p[np.abs(p @ n + d) < tol_m]
        if len(sel) < 30:
            raise ValueError('top plane: too few inliers')
        c = sel.mean(axis=0)
        n = np.linalg.svd(sel - c, full_matrices=False)[2][-1]
        d = -n @ c
    if n @ (-c) < 0:  # towards the camera (origin)
        n, d = -n, -d
    inl = np.abs(p @ n + d) < tol_m
    return n, float(d), inl


def outline_mask(mask):
    """SAM3's largest connected region with its holes filled (uint8 0/255)."""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError('empty SAM3 mask')
    big = max(contours, key=cv2.contourArea)
    out = np.zeros_like(m)
    cv2.drawContours(out, [big], -1, 255, thickness=cv2.FILLED)
    return out


def mask_surface_points(mask, P, object_xyz, step=1, tol_m=0.002, max_tilt_deg=70.0,
                        min_inlier_frac=0.3):
    """Top-surface points (cloud frame, metres) for every pixel of SAM3's filled outline.

    mask: (H, W) SAM3 mask; P: (3, 4) optical projection; object_xyz: (N, 3) the cover's depth points
    (cloud frame), used only for the plane. step: use every step-th pixel row/column.
    Returns (points (M, 3), pixels (M, 2) as u, v, info dict). Raises ValueError when it cannot be trusted
    (caller falls back to the depth points)."""
    P = np.asarray(P, float)
    obj = np.asarray(object_xyz, float)
    obj = obj[np.isfinite(obj).all(axis=1)]
    opt = cloud_to_optical(obj)
    n, d, inl = fit_top_plane(opt, tol_m)
    frac = float(inl.mean())
    if frac < min_inlier_frac:
        raise ValueError(f'top plane fits only {frac:.0%} of the depth points')
    filled = outline_mask(mask)
    v, u = np.nonzero(filled[::step, ::step])
    u, v = u * step, v * step
    if len(u) < 50:
        raise ValueError(f'SAM3 outline too small ({len(u)} px)')
    M, p4 = P[:, :3], P[:, 3]
    Mi = np.linalg.inv(M)
    C = -Mi @ p4                                            # camera centre (optical frame)
    rays = np.column_stack([u, v, np.ones(len(u))]) @ Mi.T  # ray directions
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    denom = rays @ n
    centre_ray = rays.mean(axis=0)
    tilt = float(np.degrees(np.arccos(min(1.0, abs(centre_ray @ n)))))
    if tilt > max_tilt_deg:
        raise ValueError(f'cover seen nearly edge-on ({tilt:.0f} deg)')
    with np.errstate(divide='ignore', invalid='ignore'):
        t = -(n @ C + d) / denom
    ok = np.isfinite(t) & (t > 0) & (t < 3.0)
    # Even spacing ON THE COVER: a pixel covers more of a tilted or farther surface (area ~ t^2 / cos), so
    # equal pixels would pull the mean towards the near side (~0.5 mm at 10 deg tilt). Thin the denser part.
    w = t ** 2 / np.maximum(np.abs(denom), 1e-6)
    ok &= np.random.default_rng(0).random(len(t)) < w / np.max(w[ok]) if ok.any() else ok
    pts = C + t[ok, None] * rays[ok]
    # how much of the outline had depth: the share of SAM3's pixels the depth points fall on
    uvw = opt @ M.T + p4
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = np.rint(uvw[:, :2] / uvw[:, 2:3]).astype(int)
    H, W = filled.shape
    good = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    hit = np.zeros_like(filled, bool)
    hit[uv[good, 1], uv[good, 0]] = True
    area = int((filled > 0).sum())
    coverage = float((hit & (filled > 0)).sum() / max(area, 1))
    raw_c = optical_to_cloud(opt[inl].mean(axis=0)[None])[0]
    new_c = optical_to_cloud(pts.mean(axis=0)[None])[0]
    info = {'pixels': int(ok.sum()), 'plane_inliers': int(inl.sum()), 'plane_frac': frac,
            'tilt_deg': tilt, 'depth_coverage': coverage,
            'centre_shift_mm': float(np.linalg.norm(new_c - raw_c) * 1000)}
    return optical_to_cloud(pts), np.column_stack([u[ok], v[ok]]), info
