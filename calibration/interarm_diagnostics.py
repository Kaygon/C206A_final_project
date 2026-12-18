#!/usr/bin/env python3
"""Read-only per-observation diagnostics for interarm_board.py --refine-a.
Place beside interarm_board.py. Does not modify any calibration or command robots.
"""
import argparse
from pathlib import Path
import numpy as np
import interarm_board as ib


def row(a, pair, X, Y, Z, obj):
    G, C = pair
    P = (Y if a == 'arm_a' else np.eye(4)) @ G @ X[a] @ C
    pos = 1000*np.linalg.norm(P[:3,3]-Z[:3,3])
    ang = ib.angle(Z[:3,:3].T @ P[:3,:3])
    diff = obj @ (P[:3,:3]-Z[:3,:3]).T + (P[:3,3]-Z[:3,3])
    rms = 1000*np.sqrt(np.mean(np.sum(diff**2, axis=1)))
    return float(pos), float(ang), float(rms)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session', required=True)
    p.add_argument('--leave-one-out', action='store_true', help='Refit excluding each individual training observation in turn; original holdout remains untouched during fitting')
    args = p.parse_args()
    root = Path(args.session)
    data = ib.load(root/'observations.yaml')
    report = ib.load(root/'correction.yaml')
    if report['mode'] not in ('arm_a', 'joint'):
        p.error('Run interarm_board.py solve --refine or --refine-a first')
    S = ib.measurements(data)
    obj = np.asarray(data['board']['object_points_m'], dtype=float)
    X0 = {a:ib.M(data['arms'][a]['X_live']) for a in ib.ARMS}
    X = {a:ib.M(report['arms'][a]['X_fit']) for a in ib.ARMS}
    Y = ib.M(report['Y_A_world_to_B_world']); Z = ib.M(report['board_pose_B_world'])
    for a in ib.ARMS:
        if not np.allclose(X0[a], ib.M(report['arms'][a]['X_live'])):
            p.error('Recorded TF differs from correction report')
        for split, samples in [('training', S[a][:-2]), ('validation', S[a][-2:])]:
            got = ib.stats({k:S[k][:-2] if split=='training' else S[k][-2:] for k in ib.ARMS},X,Y,Z,obj)[a]
            if any(not np.isclose(got[k],report[split][a][k],atol=1e-6) for k in got):
                p.error('Report and observations do not match; rerun solve')
    print('Index is 1-based within each arm. * = above original 5 mm / 1 deg threshold.')
    print('PnP reprojection error is in pixels; board residual is in world coordinates.')
    for a in ib.ARMS:
        print('\n'+a)
        print('  idx  split   center(mm) angle(deg) board(mm)    PnP(px) corners frames')
        for i, pair in enumerate(S[a]):
            pos,ang,rms=row(a,pair,X,Y,Z,obj)
            rec=data['arms'][a]['samples'][i]
            mark='*' if ang>1 or rms>5 else ' '
            print(f'{mark} {i+1:3d}  {"train" if i<len(S[a])-2 else "test ":5s}   {pos:10.3f} {ang:10.3f} {rms:9.3f} {rec.get("rms_px",float("nan")):10.3f} {str(rec.get("corners_min","?")):>7s} {str(rec.get("frames","?")):>6s}')
    print('\nSaved fit Jacobian condition number:', report.get('jacobian_condition'))
    if args.leave_one_out:
        train={a:S[a][:-2] for a in ib.ARMS}
        print('\nLeave-one-out diagnostics (training only; NOT a selection using the final test set).')
        print(' arm    idx  omitted board(mm)/angle(deg)  remaining A board max(mm)/angle max(deg)  change in A hand-eye(mm/deg)')
        for a in ib.ARMS:
            for i in range(len(train[a])):
                reduced={k:list(v) for k,v in train.items()}
                omitted=reduced[a].pop(i)
                try:
                    yy,zz,xx,cond=ib.fit(reduced,X0,obj,report['mode'])
                    _,ang,rms=row(a,omitted,xx,yy,zz,obj)
                    st=ib.stats(reduced,xx,yy,zz,obj)['arm_a']
                    change=ib.pose_diff(X['arm_a'],xx['arm_a'])
                    print(f' {a:5s} {i+1:4d}  {rms:9.3f}/{ang:6.3f}                 {st["board_rms_max_mm"]:9.3f}/{st["angle_max_deg"]:6.3f}                {change["translation_norm_mm"]:8.3f}/{change["rotation_deg"]:6.3f}')
                except (ValueError, np.linalg.LinAlgError) as e:
                    print(f' {a} {i+1}: fit unavailable: {e}')
    print('\nRead-only diagnostics complete. No observations excluded and no correction approved.')

if __name__ == '__main__':
    main()
