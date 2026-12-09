#!/usr/bin/env python3
"""Which way the D-shaped cover points, from its top-view points (no ROS, numpy only).

Convention (same as cover_template.py and fixture_match.py): +x = long axis, pointing to the
ROUND end of the D. The place_fixture frame from fixture_match uses it too, so after placing,
"cover +x" must lie along "fixture +x".

How: long axis by PCA, then compare the cover's width near each end. The flat end is full width
(~74 mm); the round end tapers (~45 mm, 8 mm in from the tip). The narrower end is the round end.
The width difference (mm) is the confidence: ~25 mm on a clean view, unclear below ~8 mm.
This works on raw SAM3 points (holes, gaps, a few mm of mask bleed do not matter).

  heading_xy(points_xy_m) -> dict(axis, contrast_mm, length_mm, width_mm, ...)
  flip_needed(...)        -> (flip, cos)
"""
import numpy as np

BAND_MM = (4.0, 14.0)  # band measured from each tip, mm
CENTROID_OFFSET_MM = -3.1  # template area centroid minus the middle of its long-axis extent (cover_template.yaml)


def _width(w):
    return float(np.percentile(w, 97) - np.percentile(w, 3)) if len(w) >= 8 else np.nan


def heading_xy(points_xy_m):
    """points_xy_m: (N, 2) cover points projected on the table, metres, any frame with z up."""
    xy = np.asarray(points_xy_m, float) * 1000.0
    xy = xy[np.all(np.isfinite(xy), axis=1)]
    if len(xy) < 80:
        raise ValueError(f"too few points ({len(xy)})")
    c = np.median(xy, axis=0)
    xy = xy[np.linalg.norm(xy - c, axis=1) < 90.0]  # drop stray points far from the cover
    c = xy.mean(axis=0)
    evecs = np.linalg.eigh(np.cov((xy - c).T))[1]
    ax = evecs[:, 1]
    # refine: the two long sides are straight, so the true axis gives the narrowest width
    base = np.arctan2(ax[1], ax[0])
    trials = base + np.radians(np.arange(-12, 12.01, 0.25))
    widths = [np.ptp(np.percentile((xy - c) @ np.array([-np.sin(t), np.cos(t)]), [2, 98])) for t in trials]
    t = trials[int(np.argmin(widths))]
    ax = np.array([np.cos(t), np.sin(t)])
    s = (xy - c) @ ax
    w = (xy - c) @ np.array([-ax[1], ax[0]])
    s_lo, s_hi = np.percentile(s, 1), np.percentile(s, 99)
    lo, hi = BAND_MM
    w_neg = _width(w[(s > s_lo + lo) & (s < s_lo + hi)])
    w_pos = _width(w[(s < s_hi - lo) & (s > s_hi - hi)])
    if not np.isfinite(w_neg) or not np.isfinite(w_pos):
        raise ValueError("not enough points near the ends")
    # centre = middle of the extents along both axes (robust to holes, point density, symmetric mask bleed)
    mid = c + ax * (s_hi + s_lo) / 2 + np.array([-ax[1], ax[0]]) * (np.percentile(w, 99) + np.percentile(w, 1)) / 2
    if w_pos > w_neg:  # +x must point to the narrower (round) end
        ax, w_pos, w_neg = -ax, w_neg, w_pos
    mid = mid + ax * CENTROID_OFFSET_MM
    return {"axis": ax, "contrast_mm": float(w_neg - w_pos), "round_end_width_mm": w_pos,
            "flat_end_width_mm": w_neg, "center_mm": mid,
            "length_mm": float(s_hi - s_lo), "width_mm": _width(w), "points": int(len(xy))}


def in_hand(axis_world_xy, R_world_tool0_now):
    """Cover +x (round end) expressed in tool0, from its table direction and the tool0 at the grasp
    (or after the straight-up lift, which keeps the yaw)."""
    return R_world_tool0_now.T @ np.array([axis_world_xy[0], axis_world_xy[1], 0.0])


def flip_needed(a_tool, R_world_tool0_place, R_world_fixture):
    """Decide the 180 deg turn about the tool axis.

    a_tool               cover +x in tool0 (in_hand)
    R_world_tool0_place  planned tool0 at the place (from teach), NOT flipped
    R_world_fixture      place_fixture (fixture_match frame: +x = round end of the seat)
    Returns (flip, cos): cos of the angle between the placed cover +x (no flip) and fixture +x.
    """
    placed = R_world_tool0_place @ np.asarray(a_tool, float)  # where it points after placing without a flip
    fx = R_world_fixture[:, 0]
    cos = float(placed[:2] @ fx[:2] / max(np.linalg.norm(placed[:2]) * np.linalg.norm(fx[:2]), 1e-9))
    return cos < 0.0, cos
