"""Offline geometry + CIELAB floor classification of a measured scouting map.

Requires NumPy and SciPy (already used by the scout). No ROS or robot motion.
Only remove points which are BOTH near the fitted plane and floor-colored.
The single dominant floor-color model is intentionally inspectable, not a
semantic segmenter. Never use its output as a collision/free-space map.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree


def rgb_to_lab(rgb):
    """8-bit sRGB -> CIE Lab, D65 white, without OpenCV/scikit-image."""
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.shape[-1] != 3 or not np.isfinite(rgb).all() or np.any((rgb < 0) | (rgb > 255)):
        raise ValueError('Expected finite RGB in [0,255], three channels')
    s = rgb / 255.0
    linear = np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4)
    xyz = linear @ np.array([[.4124564,.3575761,.1804375],
                             [.2126729,.7151522,.0721750],
                             [.0193339,.1191920,.9503041]]).T
    t = xyz / np.array([.95047,1.,1.08883])
    delta = 6/29
    f = np.where(t > delta**3, np.cbrt(t), t/(3*delta**2)+4/29)
    return np.stack([116*f[...,1]-16, 500*(f[...,0]-f[...,1]),
                     200*(f[...,1]-f[...,2])], axis=-1)


def dominant_color(lab, threshold):
    """Find a dense mode in Lab, then refine by the median of its inliers.

    Cap fitting sample size; test candidate modes rather than average object
    and floor colors. Threshold stays fixed, never widens to absorb outliers.
    """
    if len(lab) > 50000:
        lab = lab[np.random.default_rng(0).choice(len(lab), 50000, replace=False)]
    bins = np.floor(lab / max(threshold/2, 1.)).astype(np.int32)
    _, inv, counts = np.unique(bins, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    sums = np.zeros((len(counts),3))
    np.add.at(sums, inv, lab)
    centers = sums / counts[:,None]
    candidates = centers[np.argsort(-counts, kind='stable')[:64]]
    tree = cKDTree(lab)
    support = tree.query_ball_point(candidates, threshold, return_length=True)
    center = candidates[np.argmax(support)]
    # Refinement may move the center; keep it only if support does not drop.
    for _ in range(3):
        d = np.linalg.norm(lab-center, axis=1)
        inliers = d <= threshold
        refined = np.median(lab[inliers], axis=0)
        if np.count_nonzero(np.linalg.norm(lab-refined,axis=1)<=threshold) < inliers.sum():
            break
        center = refined
    return center


def classify(data, floor_height=.015, color_threshold=12., seed_height=.008, floor_rgb=None):
    """Return floor mask, signed vertical heights, Delta E76, diagnostics."""
    for name in ('xyz','rgb','plane','map_frame','bounds_xy'):
        if name not in data:
            raise ValueError(f'Missing {name}; use measured RGB filtered map, not clusters.npz')
    xyz = np.asarray(data['xyz'], dtype=float)
    rgb = np.asarray(data['rgb'])
    plane = np.asarray(data['plane'], dtype=float)
    bounds = np.asarray(data['bounds_xy'], dtype=float)
    if str(data['map_frame']) != 'world' or xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError('Expected nonempty finite world-frame XYZ')
    if rgb.shape != xyz.shape:
        raise ValueError('RGB shape mismatch')
    if plane.shape != (4,) or not np.isfinite(plane).all() or plane[2] <= .9 or not np.isclose(np.linalg.norm(plane[:3]),1,atol=1e-4):
        raise ValueError('Expected normalized upward RANSAC plane')
    if bounds.shape != (4,) or not np.isfinite(bounds).all() or not (bounds[0]<bounds[1] and bounds[2]<bounds[3]):
        raise ValueError('Invalid bounds_xy')
    if not all(np.isfinite(v) for v in (floor_height,color_threshold,seed_height)) or not 0 < seed_height <= floor_height or color_threshold <= 0:
        raise ValueError('Require 0 < seed-height <= floor-height and positive color threshold')
    h = (xyz @ plane[:3] + plane[3])/plane[2]
    lab = rgb_to_lab(rgb)
    seeds = np.abs(h) <= seed_height
    if floor_rgb is None:
        if seeds.sum() < 30:
            raise ValueError('Fewer than 30 near-plane color seeds; inspect the fitted plane or supply --floor-rgb R G B')
        center = dominant_color(lab[seeds], color_threshold)
    else:
        center = rgb_to_lab(np.asarray(floor_rgb,dtype=float).reshape(3))
    distance = np.linalg.norm(lab-center,axis=1)
    near = np.abs(h) <= floor_height
    floor = near & (distance <= color_threshold)
    seed_matches = seeds & (distance <= color_threshold)
    support = float(seed_matches.sum()/seeds.sum()) if seeds.any() else None
    # This RGB value is an observed representative, not a synthetic Lab->RGB conversion.
    rep = rgb[np.flatnonzero(seed_matches)[np.argmin(distance[seed_matches])]].tolist() if seed_matches.any() else None
    meta = dict(model='dominant CIELAB color + vertical plane distance',
                floor_height_m=floor_height, seed_height_m=seed_height,
                color_threshold_delta_e76=color_threshold,
                floor_lab=center.tolist(), representative_floor_rgb=rep,
                manual_floor_rgb=None if floor_rgb is None else list(floor_rgb),
                seed_points=int(seeds.sum()), seed_color_support_fraction=support,
                input_points=len(xyz), near_plane_points=int(near.sum()),
                removed_floor_points=int(floor.sum()), foreground_points=int((~floor).sum()),
                near_plane_foreground_points=int((near & ~floor).sum()),
                negative_height_foreground_points=int(((h<0)&~floor).sum()))
    return floor,h,distance,meta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True,help='filtered/consensus.npz or density.npz')
    p.add_argument('--out',type=Path,required=True,help='New output directory')
    p.add_argument('--floor-height',type=float,default=.015,help='Symmetric near-plane band in meters; not a minimum object height')
    p.add_argument('--seed-height',type=float,default=.008,help='Near-plane band used to estimate floor color (m)')
    p.add_argument('--color-threshold',type=float,default=12.,help='Maximum CIELAB Delta E76 for floor classification')
    p.add_argument('--floor-rgb',type=int,nargs=3,metavar=('R','G','B'),help='Optional known floor RGB [0,255], overrides automatic model')
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError(f'{a.out} exists; choose a new --out')
    with np.load(a.input,allow_pickle=False) as f:
        data={k:f[k] for k in f.files}
    floor,h,distance,meta=classify(data,a.floor_height,a.color_threshold,a.seed_height,a.floor_rgb)
    a.out.mkdir(parents=True,exist_ok=False)
    # Explicit metadata whitelist: do not append synthetic floor points to XYZ.
    shared={k:data[k] for k in ('map_frame','plane','bounds_xy','plane_threshold_m','max_height_m') if k in data}
    for name,mask in [('foreground',~floor),('floor_points',floor)]:
        d=dict(shared,xyz=data['xyz'][mask],rgb=data['rgb'][mask],
               height_above_floor=h[mask],floor_delta_e=distance[mask],
               source_index=np.flatnonzero(mask))
        for k in ('neighbors','view_support'):
            if k in data and data[k].shape==(len(h),): d[k]=data[k][mask]
        np.savez_compressed(a.out/f'{name}.npz',**d)
    meta['input']=str(a.input.resolve())
    (a.out/'floor_model.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta,indent=2))
    if meta['seed_color_support_fraction'] is None or meta['seed_color_support_fraction'] < .5:
        print('WARNING: floor color has weak support among near-plane seeds. Inspect both output maps before using clusters.')
    if not floor.any(): print('WARNING: no floor points removed; inspect model and thresholds.')
    if floor.all(): print('WARNING: all measured points classified as floor; inspect model and thresholds.')
    print('Floor subtraction is for object proposals only. Original maps unchanged; no robot motion.')

if __name__=='__main__':
    main()
