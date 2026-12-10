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


def image_face(folder, plane, near, cam, T, K, name):
    """Cover face points (world) from the colour image: the shiny cover gives little depth, but its outline is sharp
    in the image. The cover blob nearest `near` (bright or dark against the table, Otsu threshold in a window around
    where the cover should be), its pixels' rays cut with the face plane (table plane + 13.2 mm)."""
    import cv2
    bgr = cv2.imread(os.path.join(folder, 'rgb.png'))
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    n, d = plane  # face plane n . x = d (world), n up
    # where the cover should be in the image
    p_w = np.r_[near, (d - n[0] * near[0] - n[1] * near[1]) / n[2]]
    p_c = np.linalg.inv(T) @ np.r_[p_w, 1]
    u0, v0 = K[0, 0] * p_c[0] / p_c[2] + K[0, 2], K[1, 1] * p_c[1] / p_c[2] + K[1, 2]
    mm_px = p_c[2] / K[0, 0] * 1000  # mm per pixel at the cover
    half = int(110 / mm_px)  # window: about 22 cm across
    H, W = gray.shape
    x0, x1, y0, y1 = max(0, int(u0) - half), min(W, int(u0) + half), max(0, int(v0) - half), min(H, int(v0) + half)
    if x1 - x0 < 20 or y1 - y0 < 20:
        raise RuntimeError(f'{name}: the cover (x {near[0] * 1000:.0f} y {near[1] * 1000:.0f} mm) is outside the image')
    win = gray[y0:y1, x0:x1]
    t, _ = cv2.threshold(win, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    area_px = 6500 / mm_px ** 2  # D face area about 6500 mm^2
    best = None
    for polarity, m in (('bright', win > t), ('dark', win <= t)):
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        k, lab, stats, cents = cv2.connectedComponentsWithStats(m)
        for c in range(1, k):
            a = stats[c, cv2.CC_STAT_AREA]
            if not .5 * area_px < a < 1.6 * area_px:
                continue
            if stats[c, cv2.CC_STAT_LEFT] == 0 or stats[c, cv2.CC_STAT_TOP] == 0 or \
                    stats[c, cv2.CC_STAT_LEFT] + stats[c, cv2.CC_STAT_WIDTH] >= x1 - x0 or \
                    stats[c, cv2.CC_STAT_TOP] + stats[c, cv2.CC_STAT_HEIGHT] >= y1 - y0:
                continue  # touches the window edge: the table or something big, not the cover
            dist = np.hypot(cents[c][0] + x0 - u0, cents[c][1] + y0 - v0)
            if best is None or dist < best[0]:
                best = (dist, polarity, lab == c, a)
    if best is None:
        raise RuntimeError(f'{name}: no cover-sized blob in the image near pixel ({u0:.0f}, {v0:.0f})')
    dist, polarity, mask, a = best
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    vs, us = np.nonzero(mask)
    us, vs = us + x0, vs + y0
    rays = np.column_stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones(len(us))]) @ T[:3, :3].T
    tt = (d - cam @ n) / (rays @ n)
    P = cam + rays * tt[:, None]
    # picture of what was used
    over = bgr.copy()
    over[vs, us] = (0.5 * over[vs, us] + [0, 110, 0]).astype(np.uint8)
    cv2.rectangle(over, (x0, y0), (x1 - 1, y1 - 1), (0, 200, 255), 2)
    cv2.imwrite(os.path.join(folder, 'cover_mask.jpg'), over)
    print(f'  {name}: cover blob {polarity}, {a * mm_px ** 2:.0f} mm^2 (D face ~6500), {dist * mm_px:.0f} mm from '
          f'where it should be; see {os.path.join(folder, "cover_mask.jpg")}')
    return P


def measure(folder, near, table_z, poly, known_table=False):
    """Cover pose and table height seen in one capture. near: rough cover xy (m)."""
    P, cam, name = load_points(folder)
    meta = yaml.safe_load(open(os.path.join(folder, 'meta.yaml')))
    T, K = np.asarray(meta['T_world_optical'], float), np.asarray(meta['K'], float)
    r = np.linalg.norm(P[:, :2] - near, axis=1)
    ring = P[(r > .09) & (r < .20) & (np.abs(P[:, 2] - table_z) < .04)]
    if len(ring) < 200:
        raise RuntimeError(f'{name}: only {len(ring)} table points around the cover (camera not looking at it?)')
    # table plane z = a x + b y + c (robust: two passes)
    for _ in range(2):
        A = np.column_stack([ring[:, 0], ring[:, 1], np.ones(len(ring))])
        coef = np.linalg.lstsq(A, ring[:, 2], rcond=None)[0]
        res = ring[:, 2] - A @ coef
        ring = ring[np.abs(res) < max(.003, 2.5 * np.std(res))]
    n = np.array([-coef[0], -coef[1], 1.])
    n /= np.linalg.norm(n)
    table = float(coef @ [near[0], near[1], 1.])
    tilt = float(np.degrees(np.arccos(n[2])))
    print(f'  {name}: table z {table * 1000:.1f} mm at the cover, tilt {tilt:.1f} deg ({len(ring)} points)')
    if known_table:  # leave this camera's depth out: the table is flat at --table-z (the robot's own number)
        n = np.array([0., 0, 1])
        d = table_z + .0132
        print(f'  {name}: using the known table z {table_z * 1000:.1f} mm instead (image + camera pose only)')
    else:
        d = n @ np.array([near[0], near[1], table]) + .0132  # face plane, 13.2 mm above the table
    plate = image_face(folder, (n, d), near, cam, T, K, name)
    T0, info = pg.frame_from_points(plate, cam)
    if T0 is None:
        raise RuntimeError(f'{name}: cover not found ({info})')
    scene = pg.voxel(plate, .002, mean=True)
    Tp, q, margin = pg.fit_both_ways(scene, T0, poly)
    if Tp is None:
        raise RuntimeError(f'{name}: no outline fit ({q})')
    return {'camera': name, 'T': Tp, 'xyz': Tp[:3, 3], 'yaw': float(np.degrees(np.arctan2(Tp[1, 0], Tp[0, 0]))),
            'fit': float(q['fit']), 'margin': margin, 'table_z': table, 'points': len(plate),
            'dist': float(np.linalg.norm(cam - Tp[:3, 3])), 'P': plate}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('capture_b')
    p.add_argument('capture_a')
    p.add_argument('--near', type=float, nargs=2, metavar=('X', 'Y'), help='rough cover position (world mm)')
    p.add_argument('--table-z', type=float, default=.082)
    p.add_argument('--agree-mm', type=float, default=2.5)
    p.add_argument('--known-table', action='store_true',
                   help='put the cover on the known table height (--table-z) instead of each camera\'s depth: '
                        'then only the image and the camera pose (hand-eye calibration) count')
    p.add_argument('--overview', type=float, nargs=2, metavar=('X', 'Y'),
                   help='cover centre the overview camera saw (world mm), to compare each wrist camera with')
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
        m[key] = measure(folder, near, a.table_z, poly, a.known_table)
        r = m[key]
        x, y, z = r['xyz'] * 1000
        print(f'arm {key} camera ({r["camera"]}, {r["dist"]:.2f} m away): cover x {x:.1f} y {y:.1f} z {z:.1f} mm, '
              f'yaw {r["yaw"]:.1f} deg, fit {r["fit"]:.2f}, round end margin {r["margin"]:.2f}, '
              f'table z {r["table_z"] * 1000:.1f} mm')
        near = r['xyz'][:2]  # arm A's crop centred on what arm B saw
    if a.overview:
        for k in 'BA':
            o = (m[k]['xyz'][:2] * 1000 - np.array(a.overview))
            print(f'arm {k} - overview: x {o[0]:+.1f}  y {o[1]:+.1f} mm  (sideways {np.hypot(*o):.1f} mm)')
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
