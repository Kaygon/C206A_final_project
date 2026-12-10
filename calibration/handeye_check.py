#!/usr/bin/env python3
"""Why did the wrist hand-eye solve fail? Checks the recorded samples, no robot needed.

For a camera bolted to the arm, the camera turns exactly as much as the TCP between any two poses (the turn
angle does not depend on where the camera sits). So for every pair of samples it compares
  TCP turn (from tf / joint states)  vs  camera turn (from the board picture).
- They agree (within ~1 deg) but the board spread is big: the board moved, or the board size is wrong
  (the size scan below finds the scale that fits best).
- They disagree: the arm's tf (arm_X_tcp) does not follow the real arm, e.g. wrong joint states, or the
  picture and the arm pose were taken at different moments.

Usage:  python3 calibration/handeye_check.py --arm arm_a
        python3 calibration/handeye_check.py --arm arm_a --drop            (leave out the samples that disagree)
        python3 calibration/handeye_check.py --arm arm_a --drop --save     (and save it if the spread is < 5 mm)
"""
import argparse
import itertools
import os

import numpy as np
import yaml

import calib_common as cc
from calib_wrist_handeye import board_spread_mm, solve_handeye


def angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', required=True, choices=['arm_a', 'arm_b'])
    p.add_argument('--samples', help='samples yaml (default: calibration/<arm>_wrist_camera_handeye_samples.yaml)')
    p.add_argument('--drop', type=int, nargs='*', default=None,
                   help='sample numbers to leave out; with no numbers, leave out the ones that disagree (> 5 deg)')
    p.add_argument('--max-spread', type=float, default=5.0, help='--save only below this board spread (mm)')
    p.add_argument('--save', action='store_true',
                   help='save the solve (without the dropped samples) to camera_calibration.yaml if the spread is < 5 mm')
    a = p.parse_args()
    path = a.samples or os.path.join(cc.FOLDER, f'{a.arm}_wrist_camera_handeye_samples.yaml')
    data = yaml.safe_load(open(path))
    samples = [(np.array(G, float), np.array(C, float)) for G, C in data]
    print(f'{len(samples)} samples from {path}\n')

    rows = []
    for (i, (Gi, Ci)), (j, (Gj, Cj)) in itertools.combinations(enumerate(samples), 2):
        A = np.linalg.inv(Gi) @ Gj          # TCP motion
        B = Ci @ np.linalg.inv(Cj)          # camera motion (from the board)
        ta, tb = angle_deg(A[:3, :3]), angle_deg(B[:3, :3])
        rows.append((i, j, ta, tb, tb - ta))
    diff = np.array([r[4] for r in rows])
    print('TCP turn vs camera turn between pairs of poses (should be equal):')
    for i, j, ta, tb, d in sorted(rows, key=lambda r: -abs(r[4]))[:8]:
        print(f'  poses {i:2d}-{j:2d}: TCP {ta:6.1f} deg, camera {tb:6.1f} deg, difference {d:+6.1f}')
    print(f'  ... all {len(rows)} pairs: median |difference| {np.median(np.abs(diff)):.2f} deg, '
          f'worst {np.max(np.abs(diff)):.1f} deg')
    # which samples are bad: each sample's median disagreement with all others
    per = {k: [] for k in range(len(samples))}
    for i, j, _, _, d in rows:
        per[i].append(abs(d))
        per[j].append(abs(d))
    bad = sorted(((float(np.median(v)), k) for k, v in per.items()), reverse=True)
    print('  samples that disagree most (median |difference| with the others): '
          + ', '.join(f'#{k} {m:.1f} deg' for m, k in bad[:5]))

    res = solve_handeye(samples)
    spread, name, X, rot = res[0]
    print(f'\nsolve: {name}, board spread {spread:.1f} mm, rotation spread {rot:.1f} deg')
    # board size scan (translations of the board scale with its size; rotations do not)
    best = None
    for s in np.arange(.70, 1.31, .02):
        sc = [(G, np.block([[C[:3, :3], C[:3, 3:] * s], [C[3:]]])) for G, C in samples]
        r = solve_handeye(sc)[0]
        if best is None or r[0] < best[0]:
            best = (r[0], s)
    print(f'board size scan: best spread {best[0]:.1f} mm at {best[1]:.2f} x the configured size')

    if a.drop is not None:
        drop = set(a.drop) if a.drop else {k for m, k in bad if m > 5}
        keep = [smp for k, smp in enumerate(samples) if k not in drop]
        print(f'\nwithout samples {sorted(drop)}: {len(keep)} left')
        if len(keep) < 8:
            raise SystemExit('  fewer than 8 samples left: record again')
        r = solve_handeye(keep)
        spread2, name2, X2, rot2 = r[0]
        turns = max(angle_deg(np.linalg.inv(g1) @ g2) for (g1, _), (g2, _) in itertools.combinations(keep, 2))
        print(f'  solve: {name2}, board spread {spread2:.1f} mm, rotation spread {rot2:.1f} deg, '
              f'camera {np.linalg.norm(X2[:3, 3]) * 1000:.1f} mm from the TCP, largest turn between poses {turns:.0f} deg')
        pos = np.array([(G @ X2 @ C)[:3, 3] for G, C in keep])
        res = np.linalg.norm(pos - np.median(pos, axis=0), axis=1) * 1000
        kept_ids = [k for k in range(len(samples)) if k not in drop]
        print('  board position per sample, mm from the median (a lone big one is a bad sample): '
              + ', '.join(f'#{k} {r:.1f}' for k, r in sorted(zip(kept_ids, res), key=lambda t: -t[1])[:6]))
        if a.save:
            if spread2 >= a.max_spread:
                raise SystemExit(f'  NOT saved: spread {spread2:.1f} mm is still >= {a.max_spread} mm')
            camera = f'{a.arm}_wrist_camera'
            cfg = cc.load_config()
            cc.save_result(f'{camera}_handeye', cfg['tcp_frame'].format(arm=a.arm),
                           f'{camera}_left_camera_frame_optical', X2,
                           {'method': f'handeye_{name2}', 'samples': len(keep), 'dropped': sorted(drop),
                            'board_spread_mm': round(spread2, 3), 'publish': False})
            print('  saved. Restart the calibration publisher so it is used.')
        return

    print('\nVERDICT:')
    if np.median(np.abs(diff)) > 1.5:
        print(f'  TCP and camera turns disagree (median {np.median(np.abs(diff)):.1f} deg). The tf of '
              f'{a.arm}_tcp does not follow the real arm. Check in RViz that the {a.arm} model moves exactly like '
              'the real arm (joint states / which arm is which), then record again.')
    elif best[0] < 5 and abs(best[1] - 1) > .03:
        print(f'  The board size in calib_config.yaml is off by {(best[1] - 1) * 100:+.0f}%: measure '
              'black_square_m and gap_m again.')
    elif spread > 5:
        print('  The turns agree, so the arm and camera are fine: the board most likely moved during the '
              f'recording (or a few bad samples: {", ".join("#" + str(k) for _, k in bad[:3])}). Try without them: '
              f'python3 calibration/handeye_check.py --arm {a.arm} --drop   (add --save to keep it if the spread is < 5 mm)')
    else:
        print(f'  Looks fine ({spread:.1f} mm).')
    _ = board_spread_mm


if __name__ == '__main__':
    main()
