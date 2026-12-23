"""Geometry for the human-to-robot handover of the D-shaped cover ("plate"). numpy/scipy only, no ROS.

Plate frame (same as calibration/cover_template.yaml): origin = area centroid on the face the camera sees,
x = long axis (+x = round end of the D, when known), z = face normal pointing TOWARDS the camera.
All poses are 4x4 world-from-frame matrices, metres.

  plate_model()            face points of the D template (plate frame) + outline + size
  frame_from_points(P, cam) first plate pose from SAM3 cover points (PCA + cover_heading), or (None, reason)
  icp(model, scene, T0)    trimmed point-to-point ICP of the model onto scene points
  hand_side(scene, T)      which edge of the plate the person's hand is on
  still_seconds(history)   how long the plate has stayed within a tolerance
  steady(history)          the same against the median pose (one bad frame does not reset it) + that median pose
  grasp_pose(...)          TCP pose that grabs the plate across its width, on the half away from the hand
  in_hand(...)             cover pose in the gripper (tool0 frame) from SAM3 views after the jaw closed
"""
import os
import sys

import numpy as np
import yaml
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, '..', 'calibration', 'cover_template.yaml')
sys.path.insert(0, os.path.join(HERE, '..', 'calibration'))
from cover_heading import heading_xy  # noqa: E402

# "insertion" below = how far the TCP goes BELOW the plate's top face (negative = it stays above it).
# The TCP is between the finger pads, not at the fingertips: the 2F-85 mesh in cell_robotiq.urdf reaches 18.75 mm
# past arm_b_tcp. The handover used +7 mm here as if the TCP were the fingertips, 13 mm deeper than the table pick
# that works (TCP 19 mm above the table on this 13.2 mm cover; 10 mm hit the engine on the place).
TIP_PAST_TCP = 0.01875
THICKNESS = 0.0132
TABLE_INSERTION = THICKNESS - 0.019   # -5.8 mm: the table pick, and what "dz = 0" means for the place height
GRASP_INSERTION = -0.003              # handover: 3 mm deeper than the table pick (fingertips ~2.5 mm out below the plate): the
                                      # hand moves and the camera is a few mm off in depth, either way it still holds


def inside(poly, xy):
    """Ray-casting point-in-polygon, vectorised. poly (M,2), xy (N,2)."""
    xy = np.asarray(xy)
    near = np.all((xy >= poly.min(0)) & (xy <= poly.max(0)), axis=1)  # most camera points are nowhere near
    if not near.all():
        hit = np.zeros(len(xy), bool)
        if near.any():
            hit[near] = inside(poly, xy[near])
        return hit
    x, y = xy[:, 0][:, None], xy[:, 1][:, None]
    x0, y0 = poly[:, 0][None], poly[:, 1][None]
    x1, y1 = np.roll(poly[:, 0], -1)[None], np.roll(poly[:, 1], -1)[None]
    with np.errstate(divide='ignore', invalid='ignore'):
        cross = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
    return np.count_nonzero(cross, axis=1) % 2 == 1


def plate_model(spacing_mm=3.0, path=TEMPLATE):
    """Face points (N,3) in the plate frame (m), outline (M,2) m, and the template dict."""
    d = yaml.safe_load(open(path))
    poly = np.asarray(d['outline_mm'], float)
    lo, hi = poly.min(0), poly.max(0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], spacing_mm), np.arange(lo[1], hi[1], spacing_mm))
    xy = np.column_stack([gx.ravel(), gy.ravel()])
    xy = xy[inside(poly, xy)]
    for h in d.get('holes', []):
        xy = xy[np.linalg.norm(xy - np.asarray(h['xy_mm']), axis=1) > h['diameter_mm'] / 2 + 1]
    edge = []  # outline itself, densely: the edges are what pins the in-plane position
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        n = max(1, int(np.linalg.norm(b - a) / spacing_mm))
        edge.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    xy = np.vstack([xy] + edge)
    pts = np.column_stack([xy / 1000, np.zeros(len(xy))])
    return pts, poly / 1000, d


def width_at(poly, x):
    """Plate width (m) across the long axis at plate x (m), from the outline."""
    ys = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        if (a[0] - x) * (b[0] - x) <= 0 and a[0] != b[0]:
            ys.append(a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]))
    return float(max(ys) - min(ys)) if len(ys) >= 2 else 0.0


def make_T(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def rot_angle(R):
    return float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def voxel(P, size, mean=False):
    """One point per voxel: the first one, or (mean=True) the average, which smooths depth noise."""
    if not len(P):
        return P
    _, idx, inv = np.unique(np.floor(P / size).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    if not mean:
        return P[idx]
    inv = inv.reshape(-1)
    n = np.bincount(inv)
    return np.column_stack([np.bincount(inv, weights=P[:, k]) / n for k in range(3)])


def frame_from_points(P, cam_pos, size_range=((0.075, 0.130), (0.050, 0.100))):
    """First plate pose from SAM3 cover points in world (N,3). cam_pos: camera position (world).
    Returns (T_world_plate, info) or (None, reason). +x from cover_heading (narrower end = round end)."""
    P = np.asarray(P, float)
    P = P[np.all(np.isfinite(P), axis=1)]
    if len(P) < 150:
        return None, f'too few cover points ({len(P)})'
    c = np.median(P, axis=0)
    P = P[np.linalg.norm(P - c, axis=1) < 0.09]
    c = P.mean(0)
    w, V = np.linalg.eigh(np.cov((P - c).T))
    n = V[:, 0]
    if n @ (np.asarray(cam_pos) - c) < 0:
        n = -n
    thick = float(np.ptp(np.percentile((P - c) @ n, [3, 97])))
    if thick > 0.03:
        return None, f'not flat: {thick * 1000:.0f} mm thick (mask on the hand too?)'
    e1 = V[:, 2] - (V[:, 2] @ n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    uv = np.column_stack([(P - c) @ e1, (P - c) @ e2])
    try:
        h = heading_xy(uv)
    except ValueError as e:
        return None, f'heading: {e}'
    L, W = h['length_mm'] / 1000, h['width_mm'] / 1000
    (l0, l1), (w0, w1) = size_range
    if not (l0 <= L <= l1 and w0 <= W <= w1):
        return None, f'size {L * 1000:.0f} x {W * 1000:.0f} mm is not the cover'
    ax = h['axis'][0] * e1 + h['axis'][1] * e2
    mid = c + (h['center_mm'][0] * e1 + h['center_mm'][1] * e2) / 1000
    mid = mid + n * (np.percentile((P - c) @ n, 90))  # the face, not the middle of the noisy points
    R = np.column_stack([ax, np.cross(n, ax), n])
    return make_T(R, mid), {'length_mm': L * 1000, 'width_mm': W * 1000, 'contrast_mm': h['contrast_mm'],
                            'thick_mm': thick * 1000, 'points': len(P)}


def on_plate(P, T, poly, grow=1.15, off=0.02):
    """Share of the points P (world) that lie on the plate at T (outline grown by 15 %, within `off` of its face)."""
    q = (P - T[:3, 3]) @ T[:3, :3]
    return float(np.mean(inside(poly * grow, q[:, :2]) & (np.abs(q[:, 2]) < off))) if len(q) else 0.0


def plate_guesses(P, cam_pos, poly):
    """All poses the plate can have given SAM3's cover points in world, when the hand may hide one end of it.
    Fingers across the end leave a nearly square 75 x 73 mm piece: its long axis (frame_from_points) is then a coin
    toss, 90 deg wrong half the time. So: the face's plane, the straight sides (smallest rectangle), and from them
    every way the D fits with one end hidden or none. locate() picks the right one on the camera cloud.
    Returns [(T, side the hand must be at: '+x' / '-x' / '?')], or a reason (str)."""
    P = np.asarray(P, float)
    P = P[np.all(np.isfinite(P), axis=1)]
    if len(P) < 150:
        return f'too few cover points ({len(P)})'
    P = P[np.linalg.norm(P - np.median(P, axis=0), axis=1) < 0.09]
    keep = np.ones(len(P), bool)
    for band in (0.012, 0.006, 0.004):  # plane of the face; the rim and a few hand points are dropped
        c = P[keep].mean(0)
        n = np.linalg.eigh(np.cov((P[keep] - c).T))[1][:, 0]
        h = (P - c) @ n
        keep = np.abs(h - np.median(h)) < band
        if np.count_nonzero(keep) < 120:
            return 'the cover points are not flat (mask on the hand too?)'
    n = n if n @ (np.asarray(cam_pos) - c) > 0 else -n
    P = P[keep]
    e1 = np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    uv = np.column_stack([(P - c) @ e1, (P - c) @ e2])
    best = None
    for t in np.radians(np.arange(0, 90, 1.5)):  # direction of the straight sides
        a, b = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
        area = np.ptp(np.percentile(uv @ a, [2, 98])) * np.ptp(np.percentile(uv @ b, [2, 98]))
        if best is None or area < best[0]:
            best = (area, t)
    xmin, xmax = poly[:, 0].min(), poly[:, 0].max()
    ymid, width = (poly[:, 1].min() + poly[:, 1].max()) / 2, np.ptp(poly[:, 1])
    out = []
    for k in range(4):
        t = best[1] + k * np.pi / 2
        a, b = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
        x0, x1 = np.percentile(uv @ a, [1, 99])
        y0, y1 = np.percentile(uv @ b, [1, 99])
        if not (width - 0.018 < y1 - y0 < width + 0.014 and 0.035 < x1 - x0 < xmax - xmin + 0.02):
            continue
        R = np.column_stack([a[0] * e1 + a[1] * e2, b[0] * e1 + b[1] * e2, n])
        starts = [(x0 - xmin, '+x'), (x1 - xmax, '-x')]  # the free tip is where it is seen; the other end is held
        if x1 - x0 > xmax - xmin - 0.015:  # seen over its whole length (a thumb hides only part of an end)
            starts.insert(0, ((x0 + x1) / 2 - (xmin + xmax) / 2, '?'))
        for x, side in starts:
            out.append((make_T(R, c + R @ np.array([x, (y0 + y1) / 2 - ymid, 0.0])), side))
    return out or 'not the size of the cover'


def locate(guesses, P, poly, outline=None, min_fit=0.55):
    """Which of plate_guesses() is right, from the wrist camera's points around the plate (world, with the hand in it):
    the outline must fit AND the hand must be at the end that is hidden. Returns (T, side, quality) or (None, why, 0)."""
    outline = outline_points(poly) if outline is None else outline
    best, why = None, 'no guess fits the outline'
    for T0, side in guesses:
        T, q = track(P, T0, side, poly, outline, passes=2)
        if T is None:
            why = q
            continue
        hand, _ = hand_side(P, T, poly)
        score = q['fit'] + (0.15 if hand in ('+x', '-x') and hand == side else 0.05 if side == '?' else
                            0.0 if hand == '?' else -0.25)
        if q['fit'] >= min_fit and (best is None or score > best[0]):
            best = (score, T, side if side != '?' else (hand if hand in ('+x', '-x') else '?'), q)
    return best[1:] if best else (None, why, 0)


def kabsch(A, B):
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1., 1., np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def icp(model, scene, T0, iters=25, d0=0.03, d1=0.005, tree=None):
    """Trimmed ICP: model (plate frame) -> scene (world). Correspondences further than d (shrinking d0 -> d1)
    are ignored, so the person's fingers and the background do not pull the plate.
    Returns (T, fitness = share of model points with a scene point within 5 mm, rmse m)."""
    if len(scene) < 30:
        return T0, 0.0, np.inf
    tree = tree or cKDTree(scene)
    T = T0.copy()
    for k in range(iters):
        d = d0 + (d1 - d0) * min(1.0, k / max(iters * 0.6, 1))
        P = model @ T[:3, :3].T + T[:3, 3]
        dist, idx = tree.query(P, distance_upper_bound=d)
        m = np.isfinite(dist)
        if m.sum() < 30:
            return T, 0.0, np.inf
        R, t = kabsch(P[m], scene[idx[m]])
        T = make_T(R, t) @ T
        if np.linalg.norm(t) < 2e-5 and rot_angle(R) < 2e-4 and d <= d1 + 1e-9:
            break
    P = model @ T[:3, :3].T + T[:3, 3]
    dist, _ = tree.query(P, distance_upper_bound=0.005)
    ok = np.isfinite(dist)
    return T, float(ok.mean()), float(np.sqrt(np.mean(dist[ok] ** 2))) if ok.any() else np.inf


def without_hand(model, scene, T, side, poly, cut=0.028):
    """Drop the end the hand holds (last `cut` m of the plate and everything beyond it) from both the model and
    the scene, so ICP is not pulled towards the fingers. side '+x'/'-x', else unchanged."""
    if side not in ('+x', '-x'):
        return model, scene
    s = 1.0 if side == '+x' else -1.0
    tip = poly[:, 0].max() if s > 0 else poly[:, 0].min()
    q = (scene - T[:3, 3]) @ T[:3, :3]
    return model[s * (model[:, 0] - tip) < -cut], scene[s * (q[:, 0] - tip) < -cut]


def free_tip_correction(scene, T, side, poly, band=0.004, half=0.015):
    """Shift along the plate x that puts the model's free tip (the end NOT in the hand) on the observed one.
    The free end is unoccluded, so its extreme face point pins the position along the length."""
    if side not in ('+x', '-x'):
        return T, 0.0
    s = -1.0 if side == '+x' else 1.0  # direction of the free end
    q = (scene - T[:3, 3]) @ T[:3, :3]
    sel = (np.abs(q[:, 2]) < band) & (np.abs(q[:, 1]) < half) & (s * q[:, 0] > 0.02)
    if np.count_nonzero(sel) < 8:
        return T, 0.0
    seen = float(np.percentile(s * q[sel, 0], 98))
    model_tip = float(s * (poly[:, 0].min() if s < 0 else poly[:, 0].max()))
    shift = float(np.clip(seen - model_tip, -0.015, 0.015)) * s
    T = T.copy()
    T[:3, 3] += T[:3, 0] * shift
    return T, shift


def outline_points(poly, spacing=0.0015):
    pts = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        n = max(1, int(np.linalg.norm(b - a) / spacing))
        pts.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    return np.vstack(pts)


def outline_normals(M, outline):
    """Unit normals of the closed outline at its points M."""
    t = np.roll(outline, -1, 0) - np.roll(outline, 1, 0)
    n = np.column_stack([t[:, 1], -t[:, 0]]) / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return n[cKDTree(outline).query(M)[1]]


def kabsch2(A, B):
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1., np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def ring_hull(occ, res, join=.012):
    """Filled convex hull of the pieces of a broken ring: everything within `join` m of each other belongs together (the
    biggest such group), single pixels do not count."""
    from scipy import ndimage
    from scipy.spatial import ConvexHull
    n = max(1, int(round(join / res / 2)))
    solid = occ & (ndimage.uniform_filter(occ.astype(float), 5) > 3.5 / 25)
    lab, nl = ndimage.label(ndimage.binary_dilation(solid, np.ones((3, 3)), iterations=n))
    if nl == 0:
        return None
    ij = np.argwhere(solid & (lab == 1 + int(np.argmax(ndimage.sum(solid, lab, range(1, nl + 1))))))
    if len(ij) < 40 or np.min(np.ptp(ij, axis=0)) < 10:
        return None
    eq = ConvexHull(ij).equations
    g = np.indices(occ.shape).reshape(2, -1).T
    return np.all(g @ eq[:, :2].T + eq[:, 2] <= 1e-6, axis=1).reshape(occ.shape)


def track(scene, T_pred, side, poly, outline=None, passes=2, **kw):
    """track_once, repeated from its own result (the crop and the hand cut follow the plate)."""
    T, q_good = T_pred, None
    for _ in range(passes):
        T_new, q = track_once(scene, T, side, poly, outline, **kw)
        if T_new is None:
            # a later pass failed: keep the earlier pass with ITS quality (q is only the failure text here)
            return (None, q) if T is T_pred else (T, q_good)
        T, q_good = T_new, q
    return T, q_good


def track_once(scene, T_pred, side, poly, outline=None, res=0.002, cut=0.028, hide=None):
    """_track_once on the face as seen, and on its convex hull: the smooth white face has no texture, so the stereo camera
    often sees nothing but its rim and the holes, a broken ring (real pictures of the plate in a hand, 12/22); the D has no
    hollows. The one that fits more of the outline."""
    A = _track_once(scene, T_pred, side, poly, outline, res, cut, hide, False)
    if A[0] is not None and A[1]['fit'] >= .8:
        return A
    B = _track_once(scene, T_pred, side, poly, outline, res, cut, hide, True)
    if A[0] is None or B[0] is None:
        return B if B[0] is not None else A
    return B if B[1]['fit'] * B[1]['model_points'] > A[1]['fit'] * A[1]['model_points'] + 2 else A


def _track_once(scene, T_pred, side, poly, outline=None, res=0.002, cut=0.028, hide=None, hull=False):
    """One tracking update from raw camera points (world) around the predicted plate pose.
      1. plane of the face (points near the predicted face, hand end left out)
      2. 2D outline of the face in that plane (occupancy image, holes filled, boundary pixels)
      3. 2D ICP of the D outline (hand end left out) onto that boundary; long edges fix y and the turn
      4. the free (unheld) tip fixes the position along the length
    hide: (from, to) along the plate where the gripper's fingers are on its sides: no edge is looked for there.
    Returns (T, quality dict) or (None, reason)."""
    from scipy import ndimage
    outline = outline_points(poly) if outline is None else outline
    q = (scene - T_pred[:3, 3]) @ T_pred[:3, :3]
    s = 1.0 if side == '+x' else -1.0 if side == '-x' else 0.0
    tip = poly[:, 0].max() if s > 0 else poly[:, 0].min()
    keep_end = (s * (q[:, 0] - tip) < -cut) if s else np.ones(len(q), bool)
    box = (np.abs(q[:, 0]) < 0.08) & (np.abs(q[:, 1]) < 0.065) & keep_end
    # first the half that no finger reaches (fingers lie 6-16 mm above the face: with 45 mm of it covered they tilted the
    # plane by 10 deg), then everything that lies in that plane
    far = box & (s * (q[:, 0] - tip) < -0.050) if s else box
    sel = far & (np.abs(q[:, 2]) < 0.012)
    if np.count_nonzero(sel) < 60:
        return None, f'{np.count_nonzero(sel)} points near the predicted face'
    for part, band in ((far, 0.006), (far, 0.004), (box, 0.004), (box, 0.004)):
        Q = q[sel]
        c = Q.mean(0)
        n = np.linalg.eigh(np.cov((Q - c).T))[1][:, 0]
        if n[2] < 0:
            n = -n
        if n[2] < np.cos(np.radians(30)):
            return None, 'face turned > 30 deg since the last frame'
        sel = part & (np.abs((q - c) @ n) < band)
        if np.count_nonzero(sel) < 60:
            return None, 'face too sparse'
    # plate frame with the new normal (x = old x projected)
    ex = np.array([1., 0, 0]) - n[0] * n
    ex /= np.linalg.norm(ex)
    R1 = np.column_stack([ex, np.cross(n, ex), n])
    o1 = np.array([0., 0, 0]) + ((c - 0) @ n) * n  # origin moved onto the face plane
    uv = ((q[sel] - o1) @ R1)[:, :2]
    # occupancy -> boundary
    lo = np.array([-0.085, -0.07])
    shape = (int(0.17 / res), int(0.14 / res))
    ij = np.floor((uv - lo) / res).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < shape[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < shape[1])
    occ = np.zeros(shape, bool)
    occ[ij[ok, 0], ij[ok, 1]] = True
    if hull:
        occ = ring_hull(occ, res)
        if occ is None:
            return None, 'no face blob'
    else:
        occ = ndimage.binary_fill_holes(ndimage.binary_closing(occ, np.ones((3, 3)), iterations=2))
        occ = ndimage.binary_opening(occ, np.ones((3, 3)))
        lab, nl = ndimage.label(occ)
        if nl == 0:
            return None, 'no face blob'
        occ = lab == (1 + int(np.argmax(ndimage.sum(occ, lab, range(1, nl + 1)))))
    if s:  # fingers can reach further over the face than `cut`: leave out as much as they hide (at most half of it)
        cols = np.flatnonzero(occ.sum(axis=1) > 0.5 * np.median(occ.sum(axis=1)[occ.any(axis=1)]))
        if len(cols):
            seen = lo[0] + ((cols.max() if s > 0 else cols.min()) + .5) * res
            cut = float(np.clip(s * (tip - seen) + 0.006, cut, 0.052))
    edge = occ & ~ndimage.binary_erosion(occ)
    if s:  # the boundary where the fingers cut the face is not the plate's edge
        ii = np.argwhere(edge)
        xs = lo[0] + (ii[:, 0] + .5) * res
        edge[ii[s * (xs - tip) > -cut - 0.004, 0], ii[s * (xs - tip) > -cut - 0.004, 1]] = False
    B = lo + (np.argwhere(edge) + .5) * res
    M = outline[(s * (outline[:, 0] - tip) < -cut - 0.004)] if s else outline
    if hide is not None:
        B, M = (X[(X[:, 0] < hide[0]) | (X[:, 0] > hide[1])] for X in (B, M))
    if len(B) < 40:
        return None, 'face outline too short'
    tree = cKDTree(B)
    R2, t2 = np.eye(2), np.zeros(2)
    for k in range(30):
        d = 0.012 + (0.003 - 0.012) * min(1.0, k / 15)
        Mp = M @ R2.T + t2
        dist, idx = tree.query(Mp, distance_upper_bound=d)
        m = np.isfinite(dist)
        if m.sum() < 30:
            return None, 'outline does not match'
        dR, dt = kabsch2(Mp[m], B[idx[m]])
        R2, t2 = dR @ R2, dR @ t2 + dt
    # Matching nearest points hardly turns the plate when most of what is left to see is its round end (held by the straight
    # end, 40 mm covered: up to 24 deg off for seconds). Distances along the edge's normal find the turn in a few steps.
    N = outline_normals(M, outline)
    for k in range(12):
        Mp, Nr = M @ R2.T + t2, N @ R2.T
        dist, idx = tree.query(Mp, distance_upper_bound=0.006 if k < 6 else 0.004)
        m = np.isfinite(dist)
        if m.sum() < 30:
            return None, 'outline does not match'
        J = np.column_stack([Nr[m], Mp[m, 0] * Nr[m, 1] - Mp[m, 1] * Nr[m, 0]])
        r = np.sum((B[idx[m]] - Mp[m]) * Nr[m], axis=1)
        dx, dy, turn = np.linalg.solve(J.T @ J + np.diag([1e-3, 1e-3, 1e-6]) * m.sum(), J.T @ r)
        turn = float(np.clip(turn, -.1, .1))
        dR = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
        R2, t2 = dR @ R2, dR @ t2 + np.array([dx, dy])
        if abs(turn) < 1e-4 and np.hypot(dx, dy) < 1e-5:
            break
    Mp = M @ R2.T + t2
    dist, _ = tree.query(Mp, distance_upper_bound=0.003)
    fit = float(np.isfinite(dist).mean())
    T2 = np.eye(4)
    T2[:2, :2], T2[:2, 3] = R2, t2
    T = T_pred @ make_T(R1, o1) @ T2
    T, shift = free_tip_correction(scene, T, side, poly)
    rmse = float(np.sqrt(np.mean(dist[np.isfinite(dist)] ** 2))) if np.isfinite(dist).any() else np.inf
    return T, {'fit': fit, 'rmse_mm': rmse * 1000, 'tip_shift_mm': shift * 1000, 'face_points': int(sel.sum()),
               'outline_points': int(len(B)), 'model_points': int(len(M))}


def hand_side(scene, T, poly, margin=0.006, reach=0.06, min_points=25):
    """Where the person holds the plate: '+x' / '-x' (an end), 'side', 'under' or '?'.
    Counts scene points just outside the plate outline (within `reach`) near the plate plane, plus points
    on top of the face near an end (fingers). Returns (side, counts)."""
    q = (scene - T[:3, 3]) @ T[:3, :3]
    xmin, xmax = poly[:, 0].min(), poly[:, 0].max()
    ymax = np.abs(poly[:, 1]).max()
    on = inside(poly, q[:, :2])
    near = np.abs(q[:, 2]) < 0.05
    counts = {'+x': 0, '-x': 0, 'side': 0, 'under': 0}
    out = ~on & near
    ex = (q[:, 0] > xmax + margin) & (q[:, 0] < xmax + reach) & (np.abs(q[:, 1]) < ymax + 0.02)
    counts['+x'] += int(np.count_nonzero(out & ex))
    ex = (q[:, 0] < xmin - margin) & (q[:, 0] > xmin - reach) & (np.abs(q[:, 1]) < ymax + 0.02)
    counts['-x'] += int(np.count_nonzero(out & ex))
    sd = (np.abs(q[:, 1]) > ymax + margin) & (np.abs(q[:, 1]) < ymax + reach) & \
         (q[:, 0] > xmin + 0.02) & (q[:, 0] < xmax - 0.02)
    counts['side'] = int(np.count_nonzero(out & sd))
    top = on & (q[:, 2] > 0.008) & (q[:, 2] < 0.05)  # fingers on the face
    counts['+x'] += int(np.count_nonzero(top & (q[:, 0] > xmax / 3)))
    counts['-x'] += int(np.count_nonzero(top & (q[:, 0] < xmin / 3)))
    counts['under'] = int(np.count_nonzero(on & (q[:, 2] < -0.02) & (q[:, 2] > -0.06)))
    best = max(counts, key=counts.get)
    ranked = sorted(counts.values(), reverse=True)
    if ranked[0] < min_points or ranked[0] < 2 * ranked[1]:
        return '?', counts
    return best, counts


GRASP_X = (-0.015, 0.0, 0.015)  # where along the plate the jaw can take it


def jaw_lanes(scene, T, poly):
    """Is something (a finger, the palm) where the gripper's two fingers go down beside the plate? Number of camera
    points in both lanes for each grasp position of GRASP_X: ~0 = free. This is what keeps your fingers out of the jaw,
    however you hold the plate."""
    q = (scene - T[:3, 3]) @ T[:3, :3]
    ymid, half = (poly[:, 1].min() + poly[:, 1].max()) / 2, np.ptp(poly[:, 1]) / 2
    y = np.abs(q[:, 1] - ymid)
    lane = (y > half + 0.005) & (y < half + 0.024) & (q[:, 2] > -0.024) & (q[:, 2] < 0.045)
    return [int(np.count_nonzero(lane & (np.abs(q[:, 0] - x) < 0.016))) for x in GRASP_X]


def proper(T):
    """T with an exactly orthonormal rotation (poses are rounded in the tracker's messages)."""
    T = np.array(T, float)
    U, _, Vt = np.linalg.svd(T[:3, :3])
    T[:3, :3] = U @ Vt
    return T


def pose_delta(Ta, Tb):
    """(distance m, angle rad) between two plate poses; the angle ignores a 180 deg turn about z
    (a flipped D still lies in the same place)."""
    d = float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]))
    R = Ta[:3, :3].T @ Tb[:3, :3]
    a = rot_angle(R)
    return d, min(a, rot_angle(np.diag([-1., -1., 1.]) @ R))


def still_seconds(history, pos_tol=0.008, ang_tol=np.radians(5), max_gap=0.5):
    """history: list of (t, T) oldest first. Seconds the plate has stayed within tol of the newest pose."""
    if not history:
        return 0.0
    t_new, T_new = history[-1]
    t_ok, t_prev = t_new, t_new
    for t, T in reversed(history[:-1]):
        d, a = pose_delta(T, T_new)
        if d > pos_tol or a > ang_tol or t_prev - t > max_gap:
            break
        t_ok, t_prev = t, t
    return float(t_new - t_ok)


def turned(T, ref):
    """T, or T turned 180 deg about the plate normal if that is closer to ref (the tracker may swap the D's ends)."""
    F = T @ np.diag([-1., -1., 1., 1.])
    return F if rot_angle(ref[:3, :3].T @ F[:3, :3]) < rot_angle(ref[:3, :3].T @ T[:3, :3]) else T


def average_pose(poses):
    """Median position + mean rotation of plate poses (newest last; the D direction follows the newest)."""
    from scipy.spatial.transform import Rotation
    P = [turned(T, poses[-1]) for T in poses]
    return make_T(Rotation.from_matrix(np.array([T[:3, :3] for T in P])).mean().as_matrix(),
                  np.median([T[:3, 3] for T in P], axis=0))


def steady(history, pos_tol=0.010, ang_tol=np.radians(8), window=1.0, outliers=0.1, max_gap=0.7):
    """history: list of (t, T) oldest first. Returns (seconds, T_avg, frames averaged).
    Seconds the plate has stayed within tol of its median pose over the last `window` s, with 1 frame in 10 allowed
    outside. still_seconds compares everything with the NEWEST frame: one noisy frame there resets it to 0."""
    if not history:
        return 0.0, None, 0
    t_new = history[-1][0]
    recent = [T for t, T in history if t_new - t <= window]
    T_avg = average_pose(recent)
    t_ok, t_prev, bad = t_new, t_new, 0
    for n, (t, T) in enumerate(reversed(history), 1):
        d, a = pose_delta(T, T_avg)
        out = d > pos_tol or a > ang_tol
        bad += out
        if bad > max(1, outliers * n) or t_prev - t > max_gap:
            break
        t_prev = t
        if not out:
            t_ok = t
    return float(t_new - t_ok), T_avg, len(recent)


def drift(T_ref, T):
    """How far the plate went from T_ref, along the plate's own axes (m): (length, across = jaw axis, normal), deg."""
    dp = T_ref[:3, :3].T @ (T[:3, 3] - T_ref[:3, 3])
    return dp, float(np.degrees(pose_delta(T_ref, T)[1]))


def grasp_at(T_plate, gx, R_tcp_ref, poly, insertion=GRASP_INSERTION, roll=1):
    """TCP pose (world) that takes the plate across its width at `gx` (m along the plate), and that width.
    TCP z = into the face, TCP x = jaw axis. The jaw is symmetrical: roll 1 = the way round that is nearest to
    R_tcp_ref, -1 = the other one (180 deg)."""
    n, ex, ey = T_plate[:3, 2], T_plate[:3, 0], T_plate[:3, 1]
    x = (ey if ey @ R_tcp_ref[:, 0] >= 0 else -ey) * roll
    return (make_T(np.column_stack([x, np.cross(-n, x), -n]), T_plate[:3, 3] + ex * gx - n * insertion),
            width_at(poly, gx))


def arc_step(T0, F, at, max_turn, max_move):
    """Next pose (world) on the way from T0 to F around the point `at`: turns at most max_turn (rad) and moves at
    most max_move (m), and stays as far from `at` as the two ends are (an arc, not a straight line through the hand).
    Returns (pose, True if it is F)."""
    from scipy.spatial.transform import Rotation
    w = Rotation.from_matrix(T0[:3, :3].T @ F[:3, :3]).as_rotvec()
    v0, v1 = T0[:3, 3] - at, F[:3, 3] - at
    r0, r1 = max(np.linalg.norm(v0), 1e-6), max(np.linalg.norm(v1), 1e-6)
    u0, u1 = v0 / r0, v1 / r1
    ang = float(np.arccos(np.clip(u0 @ u1, -1, 1)))
    s = min(1.0, max_turn / max(np.linalg.norm(w), 1e-9), max_move / max(ang * max(r0, r1) + abs(r1 - r0), 1e-9))
    if s >= 1.0:
        return F.copy(), True
    u = (np.sin((1 - s) * ang) * u0 + np.sin(s * ang) * u1) / np.sin(ang) if 1e-4 < ang < np.pi - 1e-3 else u1
    return make_T(T0[:3, :3] @ Rotation.from_rotvec(s * w).as_matrix(), at + u * (r0 + s * (r1 - r0))), False


def grasp_pose(T_plate, side, R_tcp_ref, poly, offset=0.015, insertion=GRASP_INSERTION):
    """TCP pose (world) that grabs the plate across its width, `offset` from the centroid towards the free end,
    TCP `insertion` below the face (fingertips TIP_PAST_TCP further).
    TCP z = approach (into the face), TCP x = jaw axis (across the width),
    x sign chosen closest to R_tcp_ref (the current TCP) so the wrist turns least.
    Returns (T_world_tcp, opening_needed_m) or (None, reason)."""
    if side not in ('+x', '-x'):
        return None, f'hand position "{side}": hold the plate by one END'
    return grasp_at(T_plate, -offset if side == '+x' else offset, R_tcp_ref, poly, insertion)


def in_hand(views, T_tool0_tcp, thickness=THICKNESS, insertion=TABLE_INSERTION):
    """Cover pose in the gripper from SAM3 views taken after the jaw closed (camera fixed on the tool).
    views: list of (N,3) cover points in the tool0 frame.
    Returns dict(a_tool, c_tool_m, dz_m, tilt_deg, jaw_offset_mm, contrast_mm, n) or raises ValueError.
      a_tool  cover +x (round end) in tool0, in the tool xy plane (as AutoFlip)
      c_tool  cover centre in tool0 (x, y; z = 0 like AutoFlip)
      dz      face depth in the hand minus a normal table grasp (insertion mm): + = sits further out"""
    x_jaw = T_tool0_tcp[:3, 0] / np.linalg.norm(T_tool0_tcp[:3, 0])
    z_tool = T_tool0_tcp[:3, 2] / np.linalg.norm(T_tool0_tcp[:3, 2])
    face_nominal = T_tool0_tcp[:3, 3] @ z_tool - insertion
    res = []
    for P in views:
        P = np.asarray(P, float)
        P = P[np.all(np.isfinite(P), axis=1)]
        if len(P) < 120:
            continue
        c = np.median(P, axis=0)
        P = P[np.linalg.norm(P - c, axis=1) < 0.09]
        n = np.linalg.eigh(np.cov((P - P.mean(0)).T))[1][:, 0]
        tilt = np.degrees(np.arccos(min(1.0, abs(n @ z_tool))))
        face = float(np.percentile(P @ z_tool, 25))  # the face nearest the camera (points behind it are the rim)
        try:
            h = heading_xy(P[:, :2])
        except ValueError:
            continue
        if not (75 <= h['length_mm'] <= 130 and 45 <= h['width_mm'] <= 100):
            continue
        c_xy = h['center_mm'] / 1000
        res.append((h['axis'], h['contrast_mm'], c_xy, face, tilt))
    if len(res) < 2:
        raise ValueError(f'only {len(res)} usable views of the cover in the gripper')
    s = sum(c * np.array([a[0], a[1]]) for a, c, *_ in res)
    if np.linalg.norm(s) < 1e-9:
        raise ValueError('round end direction unclear')
    a = s / np.linalg.norm(s)
    c = np.median(np.array([r[2] for r in res]), axis=0)
    face = float(np.median([r[3] for r in res]))
    tilt = float(np.median([r[4] for r in res]))
    c_tool = np.array([c[0], c[1], 0.0])
    jaw = float((c_tool - T_tool0_tcp[:3, 3]) @ np.array([x_jaw[0], x_jaw[1], 0.0]))
    agree = float(np.linalg.norm(s) / sum(r[1] for r in res))
    return {'a_tool': np.array([a[0], a[1], 0.0]), 'c_tool_m': c_tool, 'dz_m': face - face_nominal,
            'tilt_deg': tilt, 'jaw_offset_mm': jaw * 1000, 'contrast_mm': float(np.median([r[1] for r in res])),
            'agree': agree, 'n': len(res)}


def face_height(P, tcp_z, reach=.045):
    """How far past the TCP (m, > 0 = towards the fingertips) the face of a plate between the fingers is, from the wrist
    camera's points P in the tool0 frame. None: nothing flat and big enough there."""
    Q = P[(np.abs(P[:, 0]) < .030) & (np.abs(P[:, 1]) < .040) & (np.abs(P[:, 2] - tcp_z) < reach)]
    Q = voxel(Q, .003) if len(Q) else Q
    if len(Q) < 150:
        return None
    f = float(np.median(Q[:, 2]))
    return f - tcp_z if np.mean(np.abs(Q[:, 2] - f) < .008) > .6 else None


def face_filled(P, tcp_z):
    """Share of the middle of a gripped plate where the wrist camera (points P, tool0 frame) sees its face. The top face was
    >= 0.86 full in 277 real pictures; only a ring there means that the hollow underside looks at the camera. None: no plate."""
    f = face_height(P, tcp_z)
    if f is None:
        return None
    Q = P[(np.abs(P[:, 0]) < .024) & (P[:, 1] > -.030) & (P[:, 1] < .010) & (np.abs(P[:, 2] - tcp_z - f) < .012)]
    return len(np.unique(np.floor(Q[:, :2] / .004), axis=0)) / 120.


def in_jaw(P, tcp_z, poly, outline=None, poses=None):
    """The plate between the closed fingers, from the wrist camera's points P in the tool0 frame (x along the jaw, z the
    way it goes in). The long sides lie on the finger pads, so only the place along them and the D's direction are open.
    poses: start from these only. Returns (T_tool0_plate, outline points that match) or (None, 0)."""
    outline = outline_points(poly) if outline is None else outline
    P = P[(np.abs(P[:, 0]) < 0.08) & (np.abs(P[:, 1]) < 0.10) & (np.abs(P[:, 2] - tcp_z) < 0.04)]
    P = voxel(P, 0.002) if len(P) else P
    if poses is None:
        poses = [make_T(np.array([[0., e, 0.], [e, 0., 0.], [0., 0., -1.]]), np.array([0., y, tcp_z + 0.003]))
                 for e in (1., -1.) for y in (-0.02, 0., 0.02)]
    best = (None, 0)
    for T0 in poses:
        for side in ('?', '+x', '-x'):  # nobody holds it any more, or somebody still does
            T, q = T0, None
            for _ in range(3):
                x = float(-T[:2, 3] @ T[:2, 0])  # the TCP along the plate: no edge is visible beside the fingers there
                T, q = _track_once(P, T, side, poly, outline, hide=(x - 0.022, x + 0.022))
                if T is None:
                    break
            if T is None or q['fit'] < (0.5 if side == '?' else 0.7) or abs(T[0, 0]) > np.sin(np.radians(8)):
                continue
            # the long sides alone let it slide along the plate (17 mm off in 1 of 30 real pictures). The end towards -y is
            # always in view (the other one can be outside the picture): it has to be where the face really ends
            f = (P - T[:3, 3]) @ T[:3, :3]
            f = P[(np.abs(f[:, 2]) < .004) & (np.abs(f[:, 1]) < .020)]
            edge = (np.column_stack([poly, np.zeros(len(poly))]) @ T[:3, :3].T + T[:3, 3])[np.abs(poly[:, 1]) < .020, 1]
            if len(f) < 50 or abs(np.percentile(f[:, 1], 1) - edge.min()) > .006:
                continue
            if q['fit'] * q['model_points'] > best[1]:
                best = (T, q['fit'] * q['model_points'])
    return best


def bottom_frame(T_top, thickness=THICKNESS):
    """Frame of the plate's OTHER face (seen from the far side): same x, z turned round, origin through the plate."""
    R = T_top[:3, :3] @ np.diag([1., -1., -1.])
    return make_T(R, T_top[:3, 3] - T_top[:3, 2] * thickness)


def top_from_bottom(T_bottom, thickness=THICKNESS):
    """Inverse of bottom_frame."""
    return make_T(T_bottom[:3, :3] @ np.diag([1., -1., -1.]), T_bottom[:3, 3] - T_bottom[:3, 2] * thickness)


def tool_plate(T_tool0_top, T_tool0_tcp, insertion=TABLE_INSERTION):
    """a_tool, c_tool, dz, tilt (deg) from the top-face frame of the plate in tool0 (same meaning as in_hand)."""
    a = T_tool0_top[:3, 0].copy()
    a[2] = 0.0
    a /= np.linalg.norm(a)
    c = np.array([T_tool0_top[0, 3], T_tool0_top[1, 3], 0.0])
    dz = float(T_tool0_top[2, 3] - (T_tool0_tcp[2, 3] - insertion))
    tilt = float(np.degrees(np.arccos(np.clip(-T_tool0_top[2, 2], -1, 1))))  # top normal should be tool -z
    return a, c, dz, tilt


def tool0_top_frame(a_tool, c_tool, dz, T_tool0_tcp, insertion=TABLE_INSERTION):
    """Top-face plate frame in tool0 from a measured in-hand pose (normal = tool -z, towards the flange)."""
    z = np.array([0., 0., -1.])
    x = np.array([a_tool[0], a_tool[1], 0.])
    x /= np.linalg.norm(x)
    return make_T(np.column_stack([x, np.cross(z, x), z]),
                  np.array([c_tool[0], c_tool[1], T_tool0_tcp[2, 3] - insertion + dz]))


def frame_with_normal(a_tool, n_tool):
    """Rotation of the plate in tool0 from its round-end direction (projected on the tool plane) and its normal."""
    z = np.asarray(n_tool, float) / np.linalg.norm(n_tool)
    x = np.array([a_tool[0], a_tool[1], 0.])
    x[2] = -(x[:2] @ z[:2]) / z[2]  # the direction in the face that projects onto a_tool
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def fit_both_ways(scene, T_pred, poly, outline=None):
    """Outline fit from T_pred and from T_pred turned 180 deg about its normal; the better one (round end).
    Returns (T, quality, margin) or (None, reason, 0)."""
    outline = outline_points(poly) if outline is None else outline
    flip = np.diag([-1., -1., 1., 1.])
    r1 = track(scene, T_pred, '?', poly, outline, passes=3)
    r2 = track(scene, T_pred @ flip, '?', poly, outline, passes=3)
    ok = [r for r in (r1, r2) if r[0] is not None]
    if not ok:
        return None, r1[1], 0.0
    ok.sort(key=lambda r: -r[1]['fit'])
    margin = ok[0][1]['fit'] - (ok[1][1]['fit'] if len(ok) > 1 else 0.0)
    return ok[0][0], ok[0][1], float(margin)


WIDE = dict(slides=(0., .014, -.014, .028, -.028, .042, -.042), yaws=(0., 18., -18.), tie=0.0)


def fit_grip(scene, T_pred, poly, outline=None, tie=0.08, slides=(0., .012, -.012), yaws=(0.,)):
    """fit_both_ways for a plate that was grabbed roughly: also starts from T_pred slid along the plate's length (and
    turned by `yaws` deg). If the two directions of the D fit about equally well (< tie), the direction of T_pred is
    kept. **WIDE: nothing is known about the grip (a person put the plate into the gripper).
    Returns (T, quality, margin) or (None, reason, 0)."""
    from scipy.spatial.transform import Rotation
    outline = outline_points(poly) if outline is None else outline
    best, why = [None, None], ''
    ends = (np.eye(4), np.diag([-1., -1., 1., 1.]))
    for k, s, yaw in ((k, s, y) for k in (0, 1) for s in slides for y in yaws):
        T0 = T_pred.copy()
        T0[:3, 3] += T_pred[:3, 0] * s
        T0[:3, :3] = T0[:3, :3] @ Rotation.from_euler('z', yaw, degrees=True).as_matrix()
        T, q = track(scene, T0 @ ends[k], '?', poly, outline, passes=3)
        if T is None:
            why = q
        elif best[k] is None or q['fit'] > best[k][1]['fit']:
            best[k] = (T, q)
    fits = [b[1]['fit'] if b else 0.0 for b in best]
    if not any(best):
        return None, why, 0.0
    k = int(fits[1] - fits[0] > tie) if best[0] else 1
    return best[k][0], best[k][1], float(fits[k] - fits[1 - k])


def settle_grips(grips, need=3):
    """Repeated measurements of the plate in the gripper (list of T_tool0_top with the fit margin) -> one.
    Returns (T, margin, spread m, spread deg, n) from those that agree on the D's direction, or None if < need."""
    if not grips:
        return None
    ref = grips[-1][0]
    vote = sum(np.sign(T[:3, 0] @ ref[:3, 0]) * (m + 1e-3) for T, m in grips)
    keep = [(T, m) for T, m in grips if np.sign(T[:3, 0] @ ref[:3, 0]) == np.sign(vote)]
    if len(keep) < need:
        return None
    T = average_pose([k[0] for k in keep])
    d = [pose_delta(T, k[0]) for k in keep]
    return (T, float(np.median([m for _, m in keep])), float(np.median([v[0] for v in d])),
            float(np.degrees(np.median([v[1] for v in d]))), len(keep))


def place_error(T_world_seat, T_world_plate):
    """Where the plate's centre is over the seat, in the seat frame: (x mm, y mm, height mm of the top face,
    yaw deg of the round end, tilt deg)."""
    T = np.linalg.inv(T_world_seat) @ T_world_plate
    return (*(T[:3, 3] * 1000), float(np.degrees(np.arctan2(T[1, 0], T[0, 0]))),
            float(np.degrees(np.arccos(np.clip(T[2, 2], -1, 1)))))


def find_flat_plate(P, cam_pos, iters=300, band=0.006, seed=0):
    """Is there a plate-sized flat patch among these points (e.g. the tip of an arm seen by the overview camera)?
    RANSAC plane, biggest connected flat patch, then frame_from_points' size check.
    Returns (T_world_plate, info) or (None, reason)."""
    from scipy import ndimage
    P = np.asarray(P, float)
    if len(P) < 150:
        return None, f'{len(P)} points'
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((P - a) @ n) < band
        if best is None or inl.sum() > best.sum():
            best = inl
    Q = P[best]
    # biggest connected patch in a 5 mm raster of the plane
    c = Q.mean(0)
    _, V = np.linalg.eigh(np.cov((Q - c).T))
    uv = (Q - c) @ V[:, 1:]
    ij = np.floor((uv - uv.min(0)) / 0.005).astype(int)
    occ = np.zeros(ij.max(0) + 1, bool)
    occ[ij[:, 0], ij[:, 1]] = True
    lab, nl = ndimage.label(occ)
    if nl == 0:
        return None, 'no flat patch'
    keep = lab[ij[:, 0], ij[:, 1]] == 1 + int(np.argmax(ndimage.sum(np.ones_like(occ), lab, range(1, nl + 1))))
    return frame_from_points(Q[keep], cam_pos)
