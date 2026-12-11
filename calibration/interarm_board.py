#!/usr/bin/env python3
"""Read-only ROS data collection and offline two-arm ChArUco calibration.
Place in calibration/ next to calib_common.py. Board must remain fixed throughout
one session. Both cameras may observe it sequentially. No robot commands or TF
publishing; existing calibration files are never modified.
"""
import argparse
from pathlib import Path
import shutil
import sys
import json
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ARMS = ('arm_a', 'arm_b')

def T(R, t):
    M = np.eye(4); M[:3,:3] = R; M[:3,3] = t
    return M

def inv(M):
    return T(M[:3,:3].T, -M[:3,:3].T @ M[:3,3])

def rotvec(R):
    return Rotation.from_matrix(R).as_rotvec()

def angle(R):
    return np.degrees(np.linalg.norm(rotvec(R)))

def delta(x):
    return T(Rotation.from_rotvec(x[3:]).as_matrix(), x[:3])

def mean_pose(poses):
    return T(Rotation.from_matrix(np.array(poses)[:,:3,:3]).mean().as_matrix(),
             np.mean(np.array(poses)[:,:3,3],axis=0))

def grid(cols, rows, square):
    xy = np.mgrid[0:cols,0:rows].T.reshape(-1,2).astype(float)
    xy -= [(cols-1)/2, (rows-1)/2]
    return np.c_[xy*square, np.zeros(len(xy))]

def dump(path, data):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp'); tmp.write_text(yaml.safe_dump(data,sort_keys=False)); tmp.replace(path)

def load(path):
    return yaml.safe_load(Path(path).read_text())

def M(x):
    v = np.asarray(x,dtype=float)
    if v.shape != (4,4) or not np.isfinite(v).all() or not np.allclose(v[3],[0,0,0,1]) or not np.allclose(v[:3,:3].T@v[:3,:3],np.eye(3),atol=1e-5) or abs(np.linalg.det(v[:3,:3])-1)>1e-5:
        raise ValueError('Invalid rigid transform')
    return v

def board_config(cfg, args):
    # Reuse the existing Standard Bots detector definition; the archived
    # measured config (calib_charuco_arm_a_BjT55w/calib_config.yaml) supersedes
    # the nominal 30 mm / 18 mm sizes in the current small-board config.
    board = dict(cfg['small_charuco_board'])
    if (board.get('type'), board.get('dictionary'), board.get('squares_x'), board.get('squares_y')) != ('charuco','DICT_6X6_100',5,7):
        raise ValueError('Unexpected small_charuco_board configuration; check board model 437-00020-A')
    board['square_size_m'] = args.square_in * .0254 if args.square_in is not None else .03557142857142857
    board['marker_size_m'] = args.marker_mm / 1000 if args.marker_mm is not None else .0213
    if not 0 < board['marker_size_m'] < board['square_size_m']:
        raise ValueError('Marker size must be positive and less than square size')
    return board


def estimate_charuco(cc, detect, points, frame, K, D, max_reproj):
    # Identified corners: no guessing chessboard order or 180-degree flip.
    corners = {i: p for i,p in detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)).items() if i in points}
    if len(corners) < 8: return None
    P = np.array([points[i] for i in sorted(corners)])
    if np.linalg.matrix_rank(P-P.mean(axis=0),tol=1e-6) < 2: return None
    C, rms, ids, _ = cc.solve_board_pnp(corners, points, K, D, group_size=1)
    if C is None or rms is None or not np.isfinite(rms) or rms > max_reproj or len(ids)<8: return None
    C = M(C)
    Q = np.array([points[i] for i in ids])
    if np.linalg.matrix_rank(Q-Q.mean(axis=0),tol=1e-6)<2 or np.min((Q@C[:3,:3].T+C[:3,3])[:,2])<=0: return None
    # Express the board at the center of all 24 inner corners for fitting.
    center = np.mean(list(points.values()),axis=0)
    return C@T(np.eye(3),center),float(rms),len(ids)

def paths(session):
    return Path(session)/'observations.yaml', Path(session)/'correction.yaml'

def collect(args):
    import calib_common as cc
    p, result=paths(args.session)
    cfg=cc.load_config(); world=cfg['world_frame']
    definition=board_config(cfg,args)
    detect, points=cc.make_board_detector(definition)
    obj=np.array([points[i] for i in sorted(points)])
    obj-=obj.mean(axis=0)
    board={'type':'charuco','model':'437-00020-A','definition':definition,'world':world,'object_points_m':obj.tolist()}
    data=load(p) if p.exists() else {'board':board,'arms':{}}
    if data['board']!=board: raise ValueError('Board geometry/world changed; use a new session')
    print('ChArUco:',definition)
    selected=ARMS if args.arm=='both' else (args.arm,)
    node=cc.make_camera_node([a+'_wrist_camera' for a in selected],'interarm_board')
    def capture(arm):
        cam=arm+'_wrist_camera'; tcp=cfg['tcp_frame'].format(arm=arm)
        image,info=node.wait_for_camera(cam); optical=info.header.frame_id
        K,D=cc.camera_info_to_K_D(info)
        if image.header.frame_id!=optical: raise ValueError('Image and CameraInfo frames differ')
        G0=node.lookup_still(world,tcp); X=node.lookup(tcp,optical)
        frames=node.frames_from(cam,6,timeout_s=8)
        G=node.lookup_still(world,tcp); X1=node.lookup(tcp,optical)
        if len(frames)<6: raise ValueError('Need six fresh RGB frames')
        if np.linalg.norm(G[:3,3]-G0[:3,3])>.0005 or angle(G0[:3,:3].T@G[:3,:3])>.15: raise ValueError('Arm moved during image collection')
        if not np.allclose(X,X1,atol=1e-5): raise ValueError('Camera TF changed')
        if any(f.shape[:2]!=(info.height,info.width) for f in frames): raise ValueError('Image and intrinsics dimensions differ')
        old=data['arms'].get(arm)
        if old and (old['optical']!=optical or old['tcp']!=tcp or not np.allclose(M(old['X_live']),X,atol=1e-5)):
            raise ValueError('Active camera TF changed; start a new session')
        estimates=[]
        for f in frames[1:]:
            estimate=estimate_charuco(cc,detect,points,f,K,D,args.max_reproj)
            if estimate is not None: estimates.append(estimate)
        if len(estimates)<3: raise ValueError('ChArUco not reliably detected; need at least 8 identified corners in 3 frames with low reprojection error')
        C=mean_pose([x[0] for x in estimates]); spread=max(np.linalg.norm(x[0][:3,3]-C[:3,3])*1000 for x in estimates)
        spread_deg=max(angle(C[:3,:3].T@x[0][:3,:3]) for x in estimates)
        if spread>3 or spread_deg>1: raise ValueError(f'Unstable PnP: {spread:.1f} mm / {spread_deg:.2f} deg')
        rec={'G_world_tcp':G.tolist(),'C_camera_board':C.tolist(),'rms_px':float(np.mean([x[1] for x in estimates])),'frames':len(estimates),'corners_min':min(x[2] for x in estimates)}
        return {'tcp':tcp,'optical':optical,'X_live':X.tolist(),'samples':[]},rec
    try:
        print('Keep board fixed and both arms stationary while recording. Enter=record, u=undo last recording, q=quit. No motion commands.')
        while True:
            counts={a:len(data['arms'].get(a,{}).get('samples',[])) for a in ARMS}
            cmd=input(f'{counts} > ').strip().lower()
            if cmd=='q': break
            if cmd=='u':
                for a in selected:
                    samples=data['arms'].get(a,{}).get('samples',[])
                    if samples: samples.pop()
                dump(p,data); result.unlink(missing_ok=True); continue
            if cmd: continue
            try:
                batch=[]
                for a in selected:
                    meta,rec=capture(a); batch.append((a,meta,rec))
                for a,meta,rec in batch:
                    data['arms'].setdefault(a,meta)['samples'].append(rec)
                    print(f"  {a}: {rec['rms_px']:.3f} px, {rec['frames']} RGB frames, >= {rec['corners_min']} identified corners")
                dump(p,data); result.unlink(missing_ok=True)
            except (RuntimeError,ValueError,cv2.error) as e: print(f'  not recorded: {e}')
    finally: cc.shutdown(node)

def measurements(data):
    return {a:[(M(s['G_world_tcp']),M(s['C_camera_board'])) for s in data['arms'][a]['samples']] for a in ARMS}

def reference_board(samples, Xb, obj):
    """Estimate the stationary board from arm B alone, with the original robust loss."""
    boards=[G@Xb@C for G,C in samples]
    Z0=mean_pose(boards)
    radius=max(np.max(np.linalg.norm(obj,axis=1)),.05)
    def residual(x):
        Z=delta(x)@Z0
        return np.concatenate([np.r_[P[:3,3]-Z[:3,3],radius*rotvec(Z[:3,:3].T@P[:3,:3])] for P in boards])
    opt=least_squares(residual,np.zeros(6),x_scale='jac',loss='soft_l1',f_scale=.003,max_nfev=500)
    if not opt.success: raise ValueError('Reference board optimization did not converge')
    return delta(opt.x)@Z0


def fit_camera_only(samples,X0,obj):
    # Neither robot base nor B hand-eye is allowed to move. Anchor the board
    # exclusively to B training measurements, so A cannot shift the reference.
    Z=reference_board(samples['arm_b'],X0['arm_b'],obj)
    radius=max(np.max(np.linalg.norm(obj,axis=1)),.05)
    def residual(x):
        X=X0['arm_a']@delta(x)
        out=[]
        for G,C in samples['arm_a']:
            P=G@X@C
            out.extend(P[:3,3]-Z[:3,3]);out.extend(radius*rotvec(Z[:3,:3].T@P[:3,:3]))
        return np.asarray(out)
    opt=least_squares(residual,np.zeros(6),x_scale='jac',loss='soft_l1',f_scale=.003,max_nfev=500)
    if not opt.success: raise ValueError('Camera-only optimization did not converge')
    sv=np.linalg.svd(opt.jac,compute_uv=False)
    if sv[-1]<sv[0]*1e-5: raise ValueError('Camera-only calibration underconstrained')
    return np.eye(4),Z,{'arm_a':X0['arm_a']@delta(opt.x),'arm_b':X0['arm_b']},float(sv[0]/sv[-1])


def fit(samples,X0,obj,refine):
    if refine == 'camera_only': return fit_camera_only(samples,X0,obj)
    free = ARMS if refine is True or refine == "joint" else ("arm_a",) if refine == "arm_a" else ()
    boards={a:[G@X0[a]@C for G,C in samples[a]] for a in ARMS}
    Z0=mean_pose(boards['arm_b']); Y0=Z0@inv(mean_pose(boards['arm_a']))
    radius=max(np.max(np.linalg.norm(obj,axis=1)),.05)
    def unpack(x):
        Y=delta(x[:6])@Y0; Z=delta(x[6:12])@Z0
        X={a:X0[a] for a in ARMS}
        for i,a in enumerate(free):
            X[a]=X0[a]@delta(x[12+6*i:18+6*i])
        return Y,Z,X
    def residual(x):
        Y,Z,X=unpack(x); out=[]
        for a in ARMS:
            for G,C in samples[a]:
                P=(Y if a=='arm_a' else np.eye(4))@G@X[a]@C
                out.extend((P[:3,3]-Z[:3,3]));out.extend(radius*rotvec(Z[:3,:3].T@P[:3,:3]))
        return np.asarray(out)
    opt=least_squares(residual,np.zeros(12+6*len(free)),x_scale='jac',loss='soft_l1',f_scale=.003,max_nfev=500)
    if not opt.success: raise ValueError('Optimization did not converge')
    sv=np.linalg.svd(opt.jac,compute_uv=False)
    if sv[-1]<sv[0]*1e-5: raise ValueError('Calibration underconstrained: vary the wrist tilts of each refined arm about multiple independent axes')
    return (*unpack(opt.x),float(sv[0]/sv[-1]))

def stats(samples,X,Y,Z,obj):
    out={}
    for a in ARMS:
        P=[(Y if a=='arm_a' else np.eye(4))@G@X[a]@C for G,C in samples[a]]
        pos=[float(np.linalg.norm(p[:3,3]-Z[:3,3])*1000) for p in P]
        ang=[float(angle(Z[:3,:3].T@p[:3,:3])) for p in P]
        corners=[float(np.sqrt(np.mean(np.sum(((obj@p[:3,:3].T+p[:3,3])-(obj@Z[:3,:3].T+Z[:3,3]))**2,axis=1)))*1000) for p in P]
        out[a]={'center_rms_mm':float(np.sqrt(np.mean(np.square(pos)))),'center_max_mm':max(pos),'angle_max_deg':max(ang),'board_rms_max_mm':max(corners)}
    return out

def pose_diff(A,B):
    return {'translation_delta_tcp_mm': ((B[:3,3]-A[:3,3])*1000).tolist(),
            'translation_norm_mm': float(np.linalg.norm(B[:3,3]-A[:3,3])*1000),
            'rotation_deg': float(angle(A[:3,:3].T@B[:3,:3]))}

def fixed_urdf(path):
    """Undirected fixed-joint graph. Refuse to cross any movable joint."""
    root=ET.parse(path).getroot(); graph={}; joints={}
    for j in root.findall('joint'):
        if j.get('type')!='fixed': continue
        a=j.find('parent').get('link'); b=j.find('child').get('link'); o=j.find('origin')
        xyz=np.fromstring(o.get('xyz','0 0 0') if o is not None else '0 0 0',sep=' ')
        rpy=np.fromstring(o.get('rpy','0 0 0') if o is not None else '0 0 0',sep=' ')
        A=T(Rotation.from_euler('xyz',rpy).as_matrix(),xyz)
        joints[j.get('name')]=(a,b,A)
        graph.setdefault(a,[]).append((b,A)); graph.setdefault(b,[]).append((a,inv(A)))
    def lookup(a,b):
        stack=[(a,np.eye(4))]; visited=set()
        while stack:
            u,P=stack.pop()
            if u==b: return P
            if u in visited: continue
            visited.add(u)
            stack.extend((v,P@Q) for v,Q in graph.get(u,[]) if v not in visited)
        raise ValueError(f'No fixed-joint path {a} -> {b} in {path}')
    return joints,lookup

def origin_text(A):
    xyz=' '.join(f'{v:.9f}' for v in A[:3,3]); rpy=' '.join(f'{v:.9f}' for v in Rotation.from_matrix(A[:3,:3]).as_euler('xyz'))
    return f'<origin xyz="{xyz}" rpy="{rpy}"/>'

def urdf_report(data,X0,X,Y,train,test,obj,urdf,previous,mode):
    joints,lookup=fixed_urdf(urdf); world=data['board']['world']; U={}; old={}
    saved=load(previous) if Path(previous).exists() else {}
    report={'urdf':str(urdf),'previous_yaml':str(previous),'arms':{},'proposed_origins':{}}
    compatible=True
    for a in ARMS:
        info=data['arms'][a]; tcp=info['tcp']; optical=info['optical']
        U[a]=lookup(tcp,optical); entry=saved.get(a+'_wrist_camera_handeye',{})
        if entry.get('parent')==tcp and entry.get('child')==optical:
            old[a]=T(Rotation.from_quat(entry['rotation_xyzw']).as_matrix(),entry['translation'])
        live=pose_diff(U[a],X0[a]); compatible &= live['translation_norm_mm']<.1 and live['rotation_deg']<.05
        report['arms'][a]={'urdf_T_tcp_optical':U[a].tolist(),'live_T_tcp_optical':X0[a].tolist(),'fit_T_tcp_optical':X[a].tolist(),
            'urdf_to_live':live,'urdf_to_fit':pose_diff(U[a],X[a]),'live_to_fit':pose_diff(X0[a],X[a])}
        if a in old:
            report['arms'][a].update(previous_T_tcp_optical=old[a].tolist(),urdf_to_previous=pose_diff(U[a],old[a]),previous_to_fit=pose_diff(old[a],X[a]))
    report['urdf_matches_recorded_camera_tf']=bool(compatible)
    # Compare board residual for each candidate without a base correction, and
    # with its own best base-only correction fitted to training samples.
    candidates={'urdf':U,'live':X0,'new_fit':X}
    if len(old)==2: candidates['previous_yaml']=old
    report['comparison']={}
    for name,xx in candidates.items():
        if mode=='camera_only':
            z0=reference_board(train['arm_b'],X0['arm_b'],obj)
            report['comparison'][name]={'heldout_uncorrected':stats(test,xx,np.eye(4),z0,obj)}
        else:
            z0=mean_pose([G@xx['arm_b']@C for G,C in train['arm_b']])
            yy,zz,_,_=fit(train,xx,obj,False)
            report['comparison'][name]={'heldout_uncorrected':stats(test,xx,np.eye(4),z0,obj),'heldout_best_base_only':stats(test,xx,yy,zz,obj)}
    # Only valid against the same model used to acquire the samples. No edits.
    if compatible:
        if mode!='camera_only':
            name='mount_end_a_joint'; parent,child,O=joints[name]; W=lookup(world,parent)
            new=inv(W)@Y@W@O
            report['proposed_origins'][name]={'old':origin_text(O),'new':origin_text(new)}
        for a in (ARMS if mode=='joint' else ('arm_a',) if mode in ('arm_a','camera_only') else ()):
            name=a+'_wrist_camera_mount_joint'; parent,child,O=joints[name]; info=data['arms'][a]
            new=lookup(parent,info['tcp'])@X[a]@lookup(info['optical'],child)
            report['proposed_origins'][name]={'old':origin_text(O),'new':origin_text(new)}
    return report

def solve(args):
    p,result=paths(args.session); result.unlink(missing_ok=True); data=load(p); b=data['board']
    if b.get('type')!='charuco': raise ValueError('Old checkerboard session; collect a new ChArUco session')
    obj=np.asarray(b['object_points_m'],dtype=float)
    if not all(a in data['arms'] for a in ARMS): raise ValueError('Record both arms first')
    S=measurements(data); X0={a:M(data['arms'][a]['X_live']) for a in ARMS}
    mode='camera_only' if args.camera_only else 'joint' if args.refine else 'arm_a' if args.refine_a else 'base_only'
    free=ARMS if mode=='joint' else ('arm_a',) if mode in ('arm_a','camera_only') else ()
    nmin=10 if free else 5
    if min(map(len,S.values()))<nmin: raise ValueError(f'Need at least {nmin} observations per arm (last two held out)')
    train={a:S[a][:-2] for a in ARMS}; test={a:S[a][-2:] for a in ARMS}
    if free:
        for a in free:
            R0=train[a][0][0][:3,:3]; v=np.array([rotvec(R0.T@G[:3,:3]) for G,C in train[a]])
            sv=np.linalg.svd(v,compute_uv=False)
            if sv[1]<.2 or sv[0]<.5: raise ValueError(f'{a}: need independent wrist tilts about two or more axes')
    Z0=reference_board(train['arm_b'],X0['arm_b'],obj) if mode=='camera_only' else mean_pose([G@X0['arm_b']@C for G,C in train['arm_b']]); before=stats(test,X0,np.eye(4),Z0,obj)
    Y,Z,X,condition=fit(train,X0,obj,mode)
    training=stats(train,X,Y,Z,obj); validation=stats(test,X,Y,Z,obj)
    if mode=='camera_only': print('CAMERA ONLY: both bases and B hand-eye fixed; board reference estimated from B training observations only.')
    print('Held-out BEFORE (mm / deg):',json.dumps(before,indent=2)); print('Training:',json.dumps(training,indent=2));print('Held-out AFTER:',json.dumps(validation,indent=2))
    passed=all(v['board_rms_max_mm']<=args.max_mm and v['angle_max_deg']<=args.max_deg for s in [training,validation] for v in s.values())
    report={'validated':passed,'mode':mode,'world':b['world'],'Y_A_world_to_B_world':Y.tolist(),'board_pose_B_world':Z.tolist(),'before':before,'training':training,'validation':validation,'jacobian_condition':condition,'thresholds':{'max_mm':args.max_mm,'max_deg':args.max_deg},'arms':{a:{'optical':data['arms'][a]['optical'],'X_live':X0[a].tolist(),'X_fit':X[a].tolist()} for a in ARMS}}
    if args.urdf:
        report['urdf_comparison']=urdf_report(data,X0,X,Y,train,test,obj,args.urdf,args.previous,mode)
        comparison=report['urdf_comparison']
        for a,entry in comparison['arms'].items():
            print(a, 'URDF comparison:')
            for key in ('urdf_to_live','urdf_to_previous','urdf_to_fit','previous_to_fit'):
                if key in entry:
                    d=entry[key]; print(f"  {key}: {d['translation_norm_mm']:.3f} mm / {d['rotation_deg']:.3f} deg")
        key='heldout_uncorrected' if mode=='camera_only' else 'heldout_best_base_only'
        print('Held-out comparison (board RMS max mm / angle max deg, '+('fixed bases, same B reference' if mode=='camera_only' else 'after independent base fit')+'):')
        for name,v in comparison['comparison'].items():
            print(' ',name, {a:[round(x['board_rms_max_mm'],3),round(x['angle_max_deg'],3)] for a,x in v[key].items()})
        if not comparison['urdf_matches_recorded_camera_tf']:
            print('WARNING: URDF camera transforms differ from recorded TF; no joint origins proposed.')
        elif passed:
            print('Proposed URDF edits (not applied; verify base model unchanged since collection):')
            for name,v in comparison['proposed_origins'].items(): print(name,'\n  old:',v['old'],'\n  new:',v['new'])
        if not passed: comparison['proposed_origins']={}
    dump(result,report)
    print('A world correction translation (mm):',np.round(Y[:3,3]*1000,3),'rotation (deg):',angle(Y[:3,:3]))
    for a in ARMS:
        d=inv(X0[a])@X[a]; print(a,'hand-eye change (mm / deg):',np.linalg.norm(d[:3,3])*1000,angle(d[:3,:3]))
    print('PASS' if passed else 'FAIL — do not use correction; inspect residuals and validate independently',result)
    if not passed: return 2
    return 0

def corrected_pose(P,Y,X0,X,arm):
    return (Y if arm=='arm_a' else np.eye(4))@P@inv(X0)@X

def correct(args):
    _,path=paths(args.session); r=load(path)
    if not r['validated']: raise ValueError('Calibration failed validation')
    src=Path(args.capture); dst=Path(args.out); meta=load(src/'meta.yaml'); arm=meta['camera'].removesuffix('_wrist_camera')
    if arm not in ARMS or meta['camera']!=arm+'_wrist_camera' or meta['optical_frame']!=r['arms'][arm]['optical']: raise ValueError('Unexpected capture camera/optical frame')
    if meta.get('interarm_board_correction'): raise ValueError('Capture already corrected')
    if not args.confirm_same_tf: raise ValueError('Use a FRESH capture with unchanged URDF/TF since collection; confirm with --confirm-same-tf')
    if dst.exists() or src.resolve() in dst.resolve().parents: raise ValueError('Output must be a new folder outside the input folder')
    a=r['arms'][arm]; P=M(meta['T_world_optical']); new=corrected_pose(P,M(r['Y_A_world_to_B_world']),M(a['X_live']),M(a['X_fit']),arm)
    meta['T_world_optical']=new.tolist();meta['interarm_board_correction']={'source':str(path.resolve()),'original_T_world_optical':P.tolist(),'mode':r['mode']}
    shutil.copytree(src,dst);dump(dst/'meta.yaml',meta);print('Corrected copy:',dst)

def selftest():
    rng=np.random.default_rng(7); obj=grid(4,6,.03557142857142857)
    X0={a:delta(rng.normal(size=6)*.1) for a in ARMS}; Y=delta(np.array([.04,-.02,.015,.03,-.04,.02])); Z=delta(np.array([.4,.7,.2,.02,.01,.2]))
    X={a:X0[a]@delta(rng.normal(size=6)*.025) for a in ARMS}
    for refine in [False,True,'arm_a']:
        S={a:[] for a in ARMS}; xx=X if refine is True else {'arm_a':X['arm_a'],'arm_b':X0['arm_b']} if refine=='arm_a' else X0
        for a in ARMS:
            for j in range(14):
                G=delta(rng.normal(size=6)*.35); C=inv(xx[a])@inv(G)@(inv(Y) if a=='arm_a' else np.eye(4))@Z; S[a].append((G,C))
        y,z,x,_=fit({a:S[a][:-2] for a in ARMS},X0,obj,refine)
        assert np.allclose(y,Y,atol=1e-6) and np.allclose(z,Z,atol=1e-6)
        for a in ARMS:
            assert np.allclose(x[a],xx[a],atol=1e-6)
            G,C=S[a][-1]; P=G@X0[a]; assert np.allclose(corrected_pose(P,y,X0[a],x[a],a)@C,Z,atol=1e-6)
    # Camera-only test: no base error, true camera offset on A only.
    xx={'arm_a':X['arm_a'],'arm_b':X0['arm_b']}
    S={a:[] for a in ARMS}
    for a in ARMS:
        for j in range(14):
            G=delta(rng.normal(size=6)*.35); C=inv(xx[a])@inv(G)@Z
            S[a].append((G,C))
    y,z,x,_=fit({a:S[a][:-2] for a in ARMS},X0,obj,'camera_only')
    assert np.array_equal(y,np.eye(4)) and np.array_equal(x['arm_b'],X0['arm_b'])
    assert np.allclose(z,Z,atol=1e-6) and np.allclose(x['arm_a'],xx['arm_a'],atol=1e-6)
    assert stats({a:S[a][-2:] for a in ARMS},x,y,z,obj)['arm_a']['board_rms_max_mm']<.001
    # A real base error cannot be silently fitted in camera-only mode.
    S['arm_a']=[(G,inv(xx['arm_a'])@inv(G)@inv(Y)@Z) for G,C in S['arm_a']]
    y,z,x,_=fit({a:S[a][:-2] for a in ARMS},X0,obj,'camera_only')
    assert np.array_equal(y,np.eye(4)) and np.array_equal(x['arm_b'],X0['arm_b'])
    assert np.allclose(z,Z,atol=1e-6)
    assert stats({a:S[a][:-2] for a in ARMS},x,y,z,obj)['arm_a']['board_rms_max_mm']>1
    print('PASS: synthetic base-only, arm-A-only, joint and camera-only calibration; fixed-base invariants; capture correction')

def main():
    ap=argparse.ArgumentParser(description=__doc__); sp=ap.add_subparsers(dest='cmd',required=True)
    c=sp.add_parser('collect');c.add_argument('--session',required=True);c.add_argument('--arm',choices=(*ARMS,'both'),default='both');c.add_argument('--square-in',type=float,help='Override measured square size in inches');c.add_argument('--marker-mm',type=float,help='Override measured marker size in mm');c.add_argument('--max-reproj',type=float,default=1.0)
    s=sp.add_parser('solve');s.add_argument('--session',required=True);g=s.add_mutually_exclusive_group();g.add_argument('--refine',action='store_true',help='Refine both hand-eye transforms (diagnostic)');g.add_argument('--refine-a',action='store_true',help='Refine arm A base and hand-eye, keep arm B fixed');g.add_argument('--camera-only',action='store_true',help='Refine arm A hand-eye only; both bases and arm B camera fixed');s.add_argument('--urdf',default=str(Path(__file__).resolve().parent.parent/'urdf/cell_robotiq.urdf'));s.add_argument('--previous',default=str(Path(__file__).resolve().parent/'camera_calibration.yaml'));s.add_argument('--max-mm',type=float,default=5.0);s.add_argument('--max-deg',type=float,default=1.0)
    f=sp.add_parser('correct-capture');f.add_argument('--session',required=True);f.add_argument('--capture',required=True);f.add_argument('--out',required=True);f.add_argument('--confirm-same-tf',action='store_true')
    sp.add_parser('selftest');a=ap.parse_args()
    try: return {'collect':collect,'solve':solve,'correct-capture':correct,'selftest':lambda _:selftest()}[a.cmd](a) or 0
    except (ValueError,RuntimeError,OSError,KeyError) as e: print('ERROR:',e,file=sys.stderr); return 2
if __name__=='__main__': sys.exit(main())
