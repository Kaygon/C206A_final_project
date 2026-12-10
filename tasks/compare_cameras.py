"""Do arm A's and arm B's wrist cameras put the cover in the same place (world)?

Both cameras look at the same cover lying flat on the table (calibration/capture_view.py captures). The cover's
outline is fitted in each (same fit as the handover tracker), and the two world poses are compared. The table
height each camera sees is compared too (a check on height that does not depend on the cover fit).

  python -m tasks.compare_cameras CAPTURE_B CAPTURE_A [--near X Y]   (world mm, default: the overview's cover)

Usually run for you by:  python -u -m tasks.handover --cam-check --execute
Writes <CAPTURE_A>/compare.yaml and compare.ply (arm B's points red, arm A's blue).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import yaml

from perception import plate_geometry as pg

SCENE = 'calibration/scene_latest.yaml'


def load_points(folder, step=2):
    """World points (N,3) and camera position from one capture_view folder."""
    meta = yaml.safe_load(open(os.path.join(folder, 'meta.yaml')))
    depth = np.load(os.path.join(folder, 'depth.npy'))[::step, ::step]
    K = np.asarray(meta['K'], float)
    v, u = np.mgrid[0:depth.shape[0], 0:depth.shape[1]] * step
    ok = np.isfinite(depth) & (depth > .1) & (depth < 1.5)
    d = depth[ok]
    Pc = np.column_stack([(u[ok] - K[0, 2]) * d / K[0, 0], (v[ok] - K[1, 2]) * d / K[1, 1], d])
    T = np.asarray(meta['T_world_optical'], float)
    return Pc @ T[:3, :3].T + T[:3, 3], T[:3, 3].copy(), meta.get('camera', '?')


def connected_patch(Q, near, cell=.003):
    """The connected group of points (3 mm raster, seen from above) nearest to `near` (xy, m), if it is cover-sized."""
    from scipy import ndimage
    ij = np.floor((Q[:, :2] - Q[:, :2].min(0)) / cell).astype(int)
    occ = np.zeros(ij.max(0) + 1, bool)
    occ[ij[:, 0], ij[:, 1]] = True
    occ = ndimage.binary_closing(occ, iterations=2)  # bridge small holes and depth gaps on the face
    lab, n = ndimage.label(occ)
    lab_pt = lab[ij[:, 0], ij[:, 1]]
    best, best_d = None, 1e9
    for k in range(1, n + 1):
        sel = lab_pt == k
        if sel.sum() < 150:
            continue
        d = np.linalg.norm(Q[sel, :2].mean(0) - near)
        if d < best_d:
            best, best_d = sel, d
    return Q[best] if best is not None else Q[:0]


def measure(folder, near, table_z, poly):
    """Cover pose and table height seen in one capture. near: rough cover xy (m)."""
    P, cam, name = load_points(folder)
    r = np.linalg.norm(P[:, :2] - near, axis=1)
    ring = P[(r > .10) & (r < .18) & (np.abs(P[:, 2] - table_z) < .03)]
    if len(ring) < 200:
        raise RuntimeError(f'{name}: only {len(ring)} table points around the cover (camera not looking at it?)')
    table = float(np.median(ring[:, 2]))
    # the cover's top face: the strongest height layer 4-45 mm above the table near the cover, as one connected
    # patch (other small things on the table nearby are left out)
    h = P[:, 2] - table
    near_pts = (r < .10) & (h > .004) & (h < .045)
    hist, edges = np.histogram(h[near_pts], bins=np.arange(.004, .0455, .0015))
    top = [(f'{(edges[i] + .00075) * 1000:.0f} mm', int(hist[i])) for i in np.argsort(-hist)[:4]]
    print(f'  {name}: table z {table * 1000:.1f} mm ({len(ring)} points); points above it near the cover, by height: '
          + ', '.join(f'{a} x{b}' for a, b in top))
    if hist.max() < 100:
        raise RuntimeError(f'{name}: nothing cover-like above the table near x {near[0] * 1000:.0f} '
                           f'y {near[1] * 1000:.0f} mm (camera {np.linalg.norm(cam[:2] - near) * 1000:.0f} mm '
                           'sideways from it)')
    face = edges[np.argmax(hist)] + .00075
    band = P[(r < .12) & (np.abs(h - face) < .004)]
    plate = connected_patch(band, near)
    print(f'  {name}: cover face {face * 1000:.0f} mm above the table, {len(band)} points in that layer, '
          f'{len(plate)} in the patch nearest the cover')
    if len(plate) < 150:
        raise RuntimeError(f'{name}: only {len(plate)} points on the cover near x {near[0] * 1000:.0f} '
                           f'y {near[1] * 1000:.0f} mm')
    T0, info = pg.frame_from_points(plate, cam)
    if T0 is None:
        raise RuntimeError(f'{name}: cover not found ({info})')
    scene = pg.voxel(plate, .002, mean=True)
    T, q, margin = pg.fit_both_ways(scene, T0, poly)
    if T is None:
        raise RuntimeError(f'{name}: no outline fit ({q})')
    return {'camera': name, 'T': T, 'xyz': T[:3, 3], 'yaw': float(np.degrees(np.arctan2(T[1, 0], T[0, 0]))),
            'fit': float(q['fit']), 'margin': margin, 'table_z': table, 'points': len(plate),
            'dist': float(np.linalg.norm(cam - T[:3, 3])), 'P': plate}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('capture_b')
    p.add_argument('capture_a')
    p.add_argument('--near', type=float, nargs=2, metavar=('X', 'Y'), help='rough cover position (world mm)')
    p.add_argument('--table-z', type=float, default=.082)
    p.add_argument('--agree-mm', type=float, default=2.5)
    a = p.parse_args(argv)
    if a.near:
        near = np.array(a.near) / 1000
    else:
        cover = (yaml.safe_load(open(SCENE)) or {}).get('cover') if os.path.exists(SCENE) else None
        if not cover:
            sys.exit('Give --near X Y (world mm): no cover in ' + SCENE)
        near = np.array(cover['xy_mm'][:2]) / 1000
    _, poly, _ = pg.plate_model()
    m = {}
    for key, folder in (('B', a.capture_b), ('A', a.capture_a)):
        m[key] = measure(folder, near, a.table_z, poly)
        r = m[key]
        x, y, z = r['xyz'] * 1000
        print(f'arm {key} camera ({r["camera"]}, {r["dist"]:.2f} m away): cover x {x:.1f} y {y:.1f} z {z:.1f} mm, '
              f'yaw {r["yaw"]:.1f} deg, fit {r["fit"]:.2f}, round end margin {r["margin"]:.2f}, '
              f'table z {r["table_z"] * 1000:.1f} mm')
        near = r['xyz'][:2]  # arm A's crop centred on what arm B saw
    d = (m['A']['xyz'] - m['B']['xyz']) * 1000
    dyaw = (m['A']['yaw'] - m['B']['yaw'] + 180) % 360 - 180
    flipped = abs(dyaw) > 90
    if flipped:  # one of the fits has the round end the other way: compare the axis only
        dyaw = (dyaw + 90) % 180 - 90
    dtable = (m['A']['table_z'] - m['B']['table_z']) * 1000
    h = float(np.hypot(d[0], d[1]))
    print(f'\nA - B: x {d[0]:+.1f}  y {d[1]:+.1f}  z {d[2]:+.1f} mm  (sideways {h:.1f} mm), yaw {dyaw:+.1f} deg'
          + (' (round end disagrees: axis only)' if flipped else '') + f'; table height {dtable:+.1f} mm')
    weak = [k for k in 'AB' if m[k]['fit'] < .6]
    if weak:
        print(f'  NOTE: weak outline fit for arm {", ".join(weak)} (< 0.6): look at compare.ply before trusting this.')
    if h <= a.agree_mm and abs(d[2]) <= a.agree_mm:
        print(f'RESULT: the cameras agree (within {a.agree_mm} mm). The placement error is not arm A\'s calibration.')
    else:
        print(f'RESULT: arm A\'s camera puts things {h:.1f} mm sideways (x {d[0]:+.1f}, y {d[1]:+.1f}) and '
              f'{d[2]:+.1f} mm in height from where arm B\'s camera puts them. Its seat match is off by about '
              'the same. Recalibrate arm A\'s camera, or correct its seat match by the opposite of this.')
    out = Path(a.capture_a)
    with open(out / 'compare.yaml', 'w') as f:
        yaml.safe_dump({'capture_b': a.capture_b, 'capture_a': a.capture_a,
                        'B_mm': (m['B']['xyz'] * 1000).round(1).tolist(), 'A_mm': (m['A']['xyz'] * 1000).round(1).tolist(),
                        'A_minus_B_mm': d.round(1).tolist(), 'yaw_A_minus_B_deg': round(float(dyaw), 1),
                        'table_A_minus_B_mm': round(float(dtable), 1),
                        'fit': {'A': round(m['A']['fit'], 2), 'B': round(m['B']['fit'], 2)}}, f, sort_keys=False)
    ply = out / 'compare.ply'
    if ply.exists():
        ply.unlink()
    from perception.fit_floor import write_ply
    P = np.vstack([m['B']['P'], m['A']['P']])
    C = np.vstack([np.tile([230, 40, 40], (len(m['B']['P']), 1)), np.tile([40, 90, 230], (len(m['A']['P']), 1))])
    write_ply(ply, P, C)
    print(f'saved {out / "compare.yaml"} and {ply} (arm B red, arm A blue)')
    return d


if __name__ == '__main__':
    main()
