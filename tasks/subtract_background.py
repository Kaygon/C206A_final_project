"""Offline local XYZ/RGB comparison against an empty-workspace scout map.

Input/reference: measured filtered NPZ maps in the same world frame and bounds.
Unknown reference coverage is never treated as confirmed foreground or free space.
No ROS imports, robot motion, or modification of input files.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from tasks.remove_floor import rgb_to_lab


def load_map(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def validate(data, name):
    for key in ('xyz', 'rgb', 'plane', 'bounds_xy', 'map_frame'):
        if key not in data:
            raise ValueError(f'{name}: missing {key}; use a measured filtered RGB map')
    p = np.asarray(data['xyz'], dtype=float)
    b = np.asarray(data['bounds_xy'], dtype=float)
    plane = np.asarray(data['plane'], dtype=float)
    if str(data['map_frame']) != 'world' or p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all():
        raise ValueError(f'{name}: expected nonempty finite world XYZ')
    if b.shape != (4,) or not np.isfinite(b).all() or not (b[0] < b[1] and b[2] < b[3]):
        raise ValueError(f'{name}: invalid bounds')
    if plane.shape != (4,) or not np.isfinite(plane).all() or plane[2] <= .9 or not np.isclose(np.linalg.norm(plane[:3]), 1, atol=1e-4):
        raise ValueError(f'{name}: expected normalized upward plane')
    if data['rgb'].shape != p.shape:
        raise ValueError(f'{name}: RGB shape mismatch')
    return p, rgb_to_lab(data['rgb']), b, plane


def classify(current, reference, xy_radius=.012, z_tolerance=.005, color_threshold=12., min_reference=3, k=64):
    """Background requires ONE local reference sample matching both z and Lab.

    Compare absolute world Z, not separately fitted planes. Retain positive
    geometric changes and appearance changes. Unsupported or markedly lower
    returns are uncertain. The reference may include multiple measured Z layers.
    """
    if not all(np.isfinite(v) and v > 0 for v in (xy_radius, z_tolerance, color_threshold)) or not 1 <= min_reference <= k:
        raise ValueError('Invalid comparison parameters')
    p, lab, bounds, plane = validate(current, 'current')
    ref, ref_lab, rb, rp = validate(reference, 'reference')
    if not np.allclose(bounds, rb, rtol=0, atol=1e-6):
        raise ValueError('Reference and current map must use the same XY bounds')
    # Guard against obvious coordinate/frame mismatch without aligning away thin objects.
    corners = np.array([[x, y] for x in bounds[:2] for y in bounds[2:]])
    zcur = -(corners @ plane[:2] + plane[3]) / plane[2]
    zref = -(corners @ rp[:2] + rp[3]) / rp[2]
    tree = cKDTree(ref[:, :2])
    n = len(p)
    background = np.zeros(n, bool)
    unknown = np.zeros(n, bool)
    support = np.zeros(n, np.int32)
    min_dz = np.full(n, np.inf)
    min_de = np.full(n, np.inf)
    above = np.zeros(n, bool)
    # Bound temporary array size, regardless of map size.
    for start in range(0, n, 4096):
        sl = slice(start, min(start + 4096, n))
        _, ids = tree.query(p[sl, :2], k=list(range(1, k+1)), distance_upper_bound=xy_radius, workers=-1)
        valid = ids < len(ref)
        safe = np.where(valid, ids, 0)
        dz = p[sl, 2, None] - ref[safe, 2]
        de = np.linalg.norm(lab[sl, None, :] - ref_lab[safe], axis=2)
        close_z = valid & (np.abs(dz) <= z_tolerance + 1e-10)
        matches = close_z & (de <= color_threshold)
        count = valid.sum(axis=1)
        covered = count >= min_reference
        bg = covered & matches.any(axis=1)
        # If the current return is below ALL nearby reference surfaces, don't
        # interpret it as an object added on top of the table.
        below = covered & np.all(~valid | (dz < -z_tolerance - 1e-10), axis=1)
        above[sl] = covered & np.all(~valid | (dz > z_tolerance + 1e-10), axis=1)
        background[sl] = bg
        unknown[sl] = ~covered | below
        support[sl] = count
        min_dz[sl] = np.min(np.where(valid, np.abs(dz), np.inf), axis=1)
        min_de[sl] = np.min(np.where(close_z, de, np.inf), axis=1)
    foreground = ~background & ~unknown
    # Reference plane gives a consistent height datum for downstream clustering.
    h = (p @ rp[:3] + rp[3]) / rp[2]
    meta = dict(model='local empty-workspace XYZ + CIELAB reference',
                xy_radius_m=xy_radius, z_tolerance_m=z_tolerance,
                color_threshold_delta_e76=color_threshold, min_reference_neighbors=min_reference,
                max_reference_neighbors=k, input_points=n, reference_points=len(ref),
                background_points=int(background.sum()), foreground_points=int(foreground.sum()),
                uncertain_points=int(unknown.sum()),
                foreground_above_local_reference_points=int((foreground & above).sum()),
                foreground_other_change_points=int((foreground & ~above).sum()),
                foreground_below_reference_plane_points=int((foreground & (h < 0)).sum()),
                reference_plane=rp.tolist(), current_plane=plane.tolist(),
                max_plane_height_difference_m=float(np.max(np.abs(zcur-zref))),
                reference_coverage_fraction=float(np.mean(support >= min_reference)))
    diagnostic = dict(reference_neighbors=support, reference_min_abs_dz=min_dz,
                      reference_min_delta_e_at_matching_height=min_de,
                      height_above_floor=h, above_local_reference=above)
    return foreground, background, unknown, diagnostic, meta


def run(args):
    if args.out.exists():
        raise FileExistsError(f'{args.out} exists; choose a new --out')
    cur, ref = load_map(args.input), load_map(args.reference)
    fg, bg, unknown, diag, meta = classify(cur, ref, args.xy_radius, args.z_tolerance,
                                           args.color_threshold, args.min_reference, args.max_neighbors)
    args.out.mkdir(parents=True, exist_ok=False)
    shared = dict(map_frame=cur['map_frame'], bounds_xy=cur['bounds_xy'], plane=ref['plane'])
    for key in ('plane_threshold_m', 'max_height_m'):
        if key in ref:
            shared[key] = ref[key]
    for name, mask in [('foreground', fg), ('background', bg), ('uncertain', unknown)]:
        data = dict(shared, xyz=cur['xyz'][mask], rgb=cur['rgb'][mask], source_index=np.flatnonzero(mask))
        data.update({key: val[mask] for key, val in diag.items()})
        for key in ('neighbors', 'view_support'):
            if key in cur and cur[key].shape == (len(mask),):
                data[key] = cur[key][mask]
        np.savez_compressed(args.out/f'{name}.npz', **data)
    meta.update(input=str(args.input.resolve()), reference=str(args.reference.resolve()))
    (args.out/'background_model.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(json.dumps(meta, indent=2))
    if meta['max_plane_height_difference_m'] > .01:
        print('WARNING: fitted planes differ by >10 mm; inspect calibration and reference alignment.')
    if meta['reference_coverage_fraction'] < .9:
        print('WARNING: low reference coverage; inspect uncertain.npz or acquire better reference.')
    print('Object proposals only. Unknown and removed points are not evidence of free space.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--reference', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--xy-radius', type=float, default=.012)
    p.add_argument('--z-tolerance', type=float, default=.005)
    p.add_argument('--color-threshold', type=float, default=12.)
    p.add_argument('--min-reference', type=int, default=3)
    p.add_argument('--max-neighbors', type=int, default=64)
    run(p.parse_args())


if __name__ == '__main__':
    main()
