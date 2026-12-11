#!/usr/bin/env python3
"""Independent, read-only validation of paired ChArUco captures after updating URDF.
Place beside interarm_board.py. No correction fitting, ROS commands or file writes.
Use a NEW session collected with --arm both and the corrected model active.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import interarm_board as ib


def metrics(A, B, obj):
    d = A[:3, 3] - B[:3, 3]
    corner_delta = obj @ (A[:3, :3] - B[:3, :3]).T + d
    return [float(np.linalg.norm(d)*1000),
            float(ib.angle(B[:3, :3].T @ A[:3, :3])),
            float(np.sqrt(np.mean(np.sum(corner_delta**2, axis=1)))*1000)]


def evaluate(data, max_mm=5., max_deg=1.):
    S = ib.measurements(data)
    n = len(S['arm_a'])
    if n != len(S['arm_b']) or n < 5:
        raise ValueError('Need at least five paired observations; collect a fresh session with --arm both only')
    if data['board'].get('type') != 'charuco':
        raise ValueError('Expected ChArUco observations')
    obj = np.asarray(data['board']['object_points_m'], dtype=float)
    if obj.ndim != 2 or obj.shape[1] != 3 or len(obj) < 4 or not np.isfinite(obj).all():
        raise ValueError('Invalid board points')
    X = {a: ib.M(data['arms'][a]['X_live']) for a in ib.ARMS}
    P = {a: [G @ X[a] @ C for G, C in S[a]] for a in ib.ARMS}
    paired = np.array([metrics(a,b,obj) for a,b in zip(P['arm_a'],P['arm_b'])])
    # The mean B board pose is only a reference for reporting scatter, not a
    # correction to either camera or robot. Paired errors do not use this mean.
    Z = ib.mean_pose(P['arm_b'])
    scatter = {a: np.array([metrics(p,Z,obj) for p in P[a]]) for a in ib.ARMS}
    def summary(v):
        return {'center_rms_mm':float(np.sqrt(np.mean(v[:,0]**2))),
                'center_max_mm':float(v[:,0].max()),
                'angle_max_deg':float(v[:,1].max()),
                'board_rms_max_mm':float(v[:,2].max())}
    def passes(v):
        return bool(np.all(v[:,1] <= max_deg) and np.all(v[:,2] <= max_mm))
    return paired, scatter, {'pairs':n,'paired_A_vs_B':summary(paired),
        'relative_to_mean_B':{a:summary(scatter[a]) for a in ib.ARMS},
        'paired_pass':passes(paired),
        'stationarity_pass':{a:passes(scatter[a]) for a in ib.ARMS},
        'pass':passes(paired) and all(passes(scatter[a]) for a in ib.ARMS)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session',required=True)
    p.add_argument('--max-mm',type=float,default=5.)
    p.add_argument('--max-deg',type=float,default=1.)
    args=p.parse_args()
    if not (np.isfinite(args.max_mm) and np.isfinite(args.max_deg) and args.max_mm>0 and args.max_deg>0):
        p.error('Thresholds must be positive and finite')
    try:
        data=ib.load(Path(args.session)/'observations.yaml')
        paired, scatter, report=evaluate(data,args.max_mm,args.max_deg)
        print('Recorded TF only: no base or hand-eye correction fitted or applied.')
        print('Assumes a fresh session collected with --arm both only, fixed board, stationary arms during capture.')
        print('Pair   center(mm) angle(deg) board RMS(mm)   A/B board RMS relative to mean B(mm)')
        for i,(d,t,r) in enumerate(paired):
            mark='*' if r>args.max_mm or t>args.max_deg else ' '
            print(f'{mark}{i+1:4d}  {d:10.3f} {t:10.3f} {r:13.3f}   {scatter["arm_a"][i,2]:9.3f}/{scatter["arm_b"][i,2]:.3f}')
        print(json.dumps(report,indent=2))
        print(f'Thresholds: maximum board RMS <= {args.max_mm:g} mm, maximum angle <= {args.max_deg:g} deg')
        print('PASS — relative board agreement and stationarity checks passed' if report['pass'] else 'FAIL — inspect paired and stationarity errors before operating')
        print('Relative vision validation only; not proof of absolute TCP or placement accuracy.')
        return 0 if report['pass'] else 2
    except (ValueError,KeyError,OSError,TypeError) as e:
        print('ERROR:',e,file=sys.stderr); return 2

if __name__=='__main__': sys.exit(main())
