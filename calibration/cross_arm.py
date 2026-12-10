"""Fit a local, planar mapping from Arm A seat observations to Arm B observations.
No motion commands. Capture each stationary, uncovered seat from both arms.
Run from the project root. See CROSS_ARM.md for review and deployment.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE / 'captures' / 'cross_arm'
CAM = {x: f'arm_{x}_wrist_camera' for x in ('a', 'b')}
FORMAT = 'seat-A-to-B-world-mm-v1'


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def wrap(degrees):
    return (degrees + 180.) % 360. - 180.


def observation(meta, T, score, side, source):
    require(meta['camera'] == CAM[side], f'Expected {CAM[side]}, got {meta["camera"]}')
    require(np.isfinite(T).all() and T[2, 2] > .98, 'Invalid or tilted seat pose')
    require(0 <= score <= 1.5, f'Poor outline match ({score:.2f} mm)')
    # Use the projected world +X fixture axis, never the image rotation.
    return dict(camera=meta['camera'], source=str(Path(source).resolve()),
                xy=(T[:2, 3] * 1000).tolist(), yaw=float(np.degrees(np.arctan2(T[1, 0], T[0, 0]))),
                score=float(score), time=str(meta.get('time', '')))


def fit(rows, verbose=False):
    train, test = rows['train'], rows['test']
    require(len(train) >= 3 and len(test) >= 2, 'Need >=3 training and >=2 held-out pairs')
    pairs = train + test
    used = set()
    for pair in pairs:
        for side in CAM:
            o = pair[side]
            require(o['camera'] == CAM[side] and 0 <= o['score'] <= 1.5, 'Bad camera or match score')
            require(o['source'] not in used, 'A capture was reused')
            used.add(o['source'])
    a, b = [np.asarray([p[s]['xy'] for p in pairs], float) for s in CAM]
    ya, yb = [np.asarray([p[s]['yaw'] for p in pairs], float) for s in CAM]
    require(a.shape == b.shape == (len(pairs), 2) and np.isfinite([a,b]).all()
            and np.isfinite([ya,yb]).all(), 'Invalid measurements')
    n = len(train)
    # Fit only on training centres. Yaws provide an independent check of the rotation.
    ca, cb = a[:n].mean(0), b[:n].mean(0)
    x, y = a[:n] - ca, b[:n] - cb
    require(np.linalg.svd(x, compute_uv=False)[-1] >= 20.,
            'Spread training positions across both axes (use a broad triangle)')
    require(np.max(np.abs(wrap(ya[:n] - ya[0]))) >= 10., 'Vary seat yaw by at least 10 degrees')
    for i in range(n, len(pairs)):
        require(np.min(np.linalg.norm(a[:i] - a[i], axis=1)) >= 10., 'Use distinct test positions')
    theta = np.arctan2(np.sum(x[:,0]*y[:,1] - x[:,1]*y[:,0]), np.sum(x*y))
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c,-s],[s,c]])
    t = cb - R @ ca
    err = np.linalg.norm(a @ R.T + t - b, axis=1)
    raw = np.linalg.norm(a-b, axis=1)
    yaw = wrap(ya + np.degrees(theta) - yb)
    if verbose:
        for i, p in enumerate(pairs):
            print(f'{"train" if i<n else "test "} {p["id"]}: {raw[i]:.2f} -> {err[i]:.2f} mm, '
                  f'yaw residual {yaw[i]:+.2f} deg')
        print(f'World XY rotation {np.degrees(theta):+.3f} deg, translation {t.round(3)} mm')
    require(abs(np.degrees(theta)) <= 10 and raw.max() <= 40, 'Large disagreement: inspect pairings and frames')
    require(err.max() <= 3 and np.max(np.abs(yaw)) <= 2,
            'A single rigid correction failed the 3 mm / 2 deg residual checks')
    require(np.linalg.norm(err[n:]) < np.linalg.norm(raw[n:]), 'No held-out XY improvement')
    return R, t, a


def correct(model, raw, T):
    require(model['format'] == FORMAT and raw['camera'] == CAM['a'], 'Expected Arm A to B model and A input')
    R, t, samples = fit(model)
    p = np.array(raw['xy'])
    require(np.linalg.norm(p - T[:2,3]*1000) < 1e-6, 'Pose does not match raw observation')
    require(np.all(p >= samples.min(0)-5) and np.all(p <= samples.max(0)+5)
            and np.min(np.linalg.norm(samples-p, axis=1)) <= 100, 'Outside sampled seat region')
    q = R @ p + t
    require(np.linalg.norm(q-p) <= 40, 'Correction exceeds 40 mm')
    out = T.copy()
    out[:2,3] = q / 1000
    out[:2,:3] = R @ T[:2,:3]
    return out


def apply_file(path, meta, T, score, source):
    data = Path(path).read_bytes()
    raw = observation(meta, T, score, 'a', source)
    out = correct(json.loads(data), raw, T)
    delta = (out[:2,3]-T[:2,3])*1000
    print(f'Cross-arm A->B: world delta {delta[0]:+.2f} {delta[1]:+.2f} mm')
    return out, {'cross_arm_sha256': hashlib.sha256(data).hexdigest(), 'raw_arm_a': raw}


def match_capture(folder, side):
    import cv2
    import yaml
    import fixture_match as fm
    args = fm.parse_args([str(folder), '--step', '4'])
    meta, depth, bgr = fm.load_capture(folder)
    require(meta['camera'] == CAM[side], f'Wrong camera for {side}')
    r = fm.match(meta, depth, bgr, yaml.safe_load(Path(args.template).read_text()), args)
    overlay = folder / 'cross_arm_match.jpg'
    require(cv2.imwrite(str(overlay), r['debug']), 'Could not save overlay')
    print('Inspect', overlay, 'and', folder / 'rgb.png')
    raw = observation(meta, r['T_world'], r['score_mm'], side, folder)
    return raw, r['T_world']


def record(a):
    require(re.fullmatch('[a-zA-Z0-9_-]+', a.id), 'Use a simple pair ID')
    dest = ROOT / f'{a.id}_{a.side}.json'
    require(not dest.exists(), f'{dest} exists. Use a fresh pair ID.')
    if a.folder:
        folder = Path(a.folder).resolve()
    else:
        cmd = [sys.executable, str(HERE / 'capture_view.py'), '--camera', CAM[a.side],
               '--name', f'pair_{a.id}_{a.side}']
        run = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True, timeout=60)
        print(run.stdout)
        folder = Path(re.search(r'^saved (.+)$', run.stdout, re.M)[1]).resolve()
    raw, _ = match_capture(folder, a.side)
    ROOT.mkdir(exist_ok=True, parents=True)
    with dest.open('x') as f:
        json.dump(raw, f, indent=2, allow_nan=False)
    print(f'{dest}: XY {np.round(raw["xy"], 2)} mm, yaw {raw["yaw"]:.2f} deg, score {raw["score"]:.2f} mm')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    cap = sub.add_parser('capture', help='Read a parked wrist camera or an existing --folder')
    cap.add_argument('id')
    cap.add_argument('side', choices=CAM)
    cap.add_argument('--folder')
    build = sub.add_parser('fit')
    build.add_argument('--train', nargs='+', required=True)
    build.add_argument('--test', nargs='+', required=True)
    build.add_argument('--out', type=Path, required=True)
    pre = sub.add_parser('preview', help='Offline only, never writes the live fixture')
    pre.add_argument('model', type=Path)
    pre.add_argument('folder', type=Path)
    a = p.parse_args()
    if a.action == 'capture':
        return record(a)
    if a.action == 'preview':
        raw, T = match_capture(a.folder, 'a')
        out = correct(json.loads(a.model.read_text()), raw, T)
        print('Arm A raw XY mm', raw['xy'], 'corrected XY mm', (out[:2,3]*1000).round(2))
        return
    model = {'format': FORMAT}
    for group in ('train','test'):
        model[group] = []
        for k in getattr(a, group):
            require(re.fullmatch('[a-zA-Z0-9_-]+', k), 'Bad ID')
            pair = {s:json.loads((ROOT/f'{k}_{s}.json').read_text()) for s in CAM}
            model[group].append(dict(id=k, **pair))
    fit(model, verbose=True)
    with a.out.open('x') as f:
        json.dump(model, f, indent=2, allow_nan=False)
    print('Validated pairs saved to', a.out, '(inactive until explicitly selected)')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as e:
        raise SystemExit(f'Calibration stopped: {e}')
