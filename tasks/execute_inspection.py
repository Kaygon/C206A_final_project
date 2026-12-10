"""Supervised replay of saved inspection sequence with SAM3 completion handshake.
No IK, scouting or replanning. No software collision screening.
Physical replay requires on-site operator review of every segment; hardware safety remains active.
"""
import argparse, csv, hashlib, json, subprocess, sys, time
from pathlib import Path
import numpy as np


def load_plan(session, urdf, digest):
    f=session/'sequence_plan.npz'; report=json.loads((session/'sequence_plan.json').read_text())
    if hashlib.sha256(f.read_bytes()).hexdigest()!=digest or report['sha256']!=digest:
        raise ValueError('Reviewed sequence hash mismatch')
    with np.load(f,allow_pickle=False) as z: d={k:z[k] for k in z.files}
    if str(d['urdf_sha256'])!=hashlib.sha256(urdf.read_bytes()).hexdigest(): raise ValueError('URDF changed')
    t,q,cam=d['time'],d['q'],d['camera']; ids=list(map(int,d['object_ids'])); stops=list(map(int,d['visit_indices']))
    if t.ndim!=1 or len(t)<2 or q.shape!=(len(t),6) or cam.shape!=(len(t),4,4) or not all(np.isfinite(x).all() for x in (t,q,cam)) or t[0]!=0 or np.any(np.diff(t)<=0): raise ValueError('Invalid samples')
    if float(d['speed_scale'])!=.5: raise ValueError('Unexpected reviewed speed scale')
    if not ids or ids!=report['object_order'] or len(set(ids))!=len(ids) or len(stops)!=len(ids): raise ValueError('Invalid object order')
    names=d['joint_names'].tolist(); state=dict(zip(d['state_names'].tolist(),d['state_values'].tolist()))
    if len(names)!=6 or len(set(names))!=6 or not all(np.isfinite(list(state.values()))) or not np.allclose(q[0],[state[n] for n in names],atol=1e-8,rtol=0): raise ValueError('Invalid frozen start')
    if np.max(np.abs(np.diff(q,axis=0)/np.diff(t)[:,None]))>.15*1.001: raise ValueError('Saved speed exceeds planning cap')
    segments=report['segments']; expected=[]
    for k,i in enumerate(ids):
        expected.extend([(f'transfer_to_{i}_hover',i),(f'descend_to_{i}',i)])
        if float(report['dwell_seconds'])>0: expected.append((f'inspect_{i}_hold',i))
        if k<len(ids)-1: expected.append((f'retract_from_{i}',i))
    if [(s['label'],s['object_id']) for s in segments]!=expected: raise ValueError('Unexpected segment ordering')
    end=0
    for s in segments:
        lo,hi=s['start_index'],s['end_index']; label=s['label']
        if lo!=end or not lo<hi<len(t): raise ValueError('Discontinuous segment indices')
        if not np.isclose((t[hi]-t[lo])/.5,s['duration_s'],atol=1e-6): raise ValueError('Segment duration mismatch')
        if label.startswith('inspect_') and not np.allclose(q[lo:hi+1],q[lo],atol=1e-9,rtol=0): raise ValueError('Hold contains motion')
        if label.startswith('descend_') and hi!=stops[ids.index(s['object_id'])]: raise ValueError('Inspection stop mismatch')
        end=hi
    if end!=len(t)-1: raise ValueError('Incomplete segment coverage')
    return d,report,state,names,ids


def run(a):
    import yaml, rclpy
    from rclpy.node import Node
    from rclpy.signals import SignalHandlerOptions
    from tf2_ros import Buffer, TransformListener
    from control.remaining_controller import RemainingController
    from motion_planning.robot_kinematics import RobotKinematics, errors
    from motion_planning.motion_limits import MotionLimits
    from tasks.inspect_object import BASE,CAM,PREFIX,tf_matrix,snapshot,check_state
    from tasks.inspect_sam3 import load_session
    d,report,state,names,ids=load_plan(a.session,a.urdf,a.reviewed_sha256)
    load_session(a.session,a.clusters)
    if a.out.exists(): raise FileExistsError('Use fresh recognition --out (stop previous SAM3 first)')
    if not sys.stdin.isatty(): raise RuntimeError('Interactive supervised terminal required')
    t,q,cam=d['time'],d['q'],d['camera']; limits=MotionLimits(.15,.30,.5)
    model=RobotKinematics(a.urdf,BASE,'arm_b_tcp'); limits.check_urdf(a.urdf,names)
    if names!=list(model.names) or np.any(q<model.lower) or np.any(q>model.upper): raise ValueError('Joint limits/names mismatch')
    with a.config.open() as f: cfg=yaml.safe_load(f)['arms']
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO); node=Node('inspection_sequence_execute'); child=None
    try:
        c=RemainingController(node,cfg,state); c.max_rate=limits.execution_velocity; c.acquire_s=.5
        buf=Buffer(); listener=TransformListener(buf,node)
        check_state(state,snapshot(node,c)); c.acquire()
        W=tf_matrix(buf,'world',BASE); T=tf_matrix(buf,'world',CAM)
        pe,re=errors(T,cam[0])
        if pe>.005 or re>np.deg2rad(1): raise RuntimeError('Camera start differs from reviewed plan; no motion')
        # Recover fixed camera offset from live calibrated TF; verify every stored pose.
        offset=np.linalg.inv(W@model.fk(q[0]))@T
        tcp=np.asarray([model.fk(v) for v in q]); predicted=W@tcp@offset
        if any(p>.005 or r>np.deg2rad(1) for p,r in (errors(u,v) for u,v in zip(predicted,cam))): raise RuntimeError('Saved camera path differs from live calibration')
        print('No software collision screening. Previously reported possible interference must be resolved by on-site physical review before motion. Keep hardware safety systems enabled.',flush=True)
        # Launch separate process so CUDA inference cannot stall the controller loop.
        print('Starting SAM3 child; waiting for model initialization before requesting motion authorization.',flush=True)
        child=subprocess.Popen([sys.executable,'-u','-m','tasks.inspect_sam3','--session',str(a.session),'--clusters',str(a.clusters),'--names',*a.names,'--out',str(a.out)], stdin=subprocess.DEVNULL)
        print(f'SAM3 PID {child.pid}; readiness file: {a.out / "source.json"}',flush=True)
        def wait_for(predicate,timeout,description):
            start=time.monotonic(); deadline=start+timeout; next_log=start
            while rclpy.ok() and time.monotonic()<deadline:
                rclpy.spin_once(node,timeout_sec=.02); c.verify(initial=True)
                if predicate():
                    print(f'Ready: {description}',flush=True); return
                if child.poll() is not None: raise RuntimeError(f'SAM3 exited ({child.returncode}) before {description}')
                now=time.monotonic()
                if now>=next_log:
                    print(f'Executor waiting for {description} ({now-start:.1f} s; child PID {child.pid})',flush=True); next_log=now+3.
            raise RuntimeError(f'Timed out waiting for {description}; no further movement')
        def confirm(phrase):
            # Robot is stopped and external control inactive at every gate.
            if c.active: raise RuntimeError('Cannot request authorization while external control is active')
            if child.poll() is not None: raise RuntimeError('SAM3 process stopped before authorization')
            print(f'Type {phrase} and press Enter to authorize; anything else aborts:',flush=True)
            if input().strip()!=phrase: raise RuntimeError('Operator aborted; no further motion')
            # Drain fresh feedback and enforce original frozen-state checks after input.
            c.acquire()
            if child.poll() is not None: raise RuntimeError('SAM3 process stopped during authorization')
        # Reacquire current feedback after calibration validation.
        c.acquire(); check_state(state,snapshot(node,c))
        wait_for(lambda:(a.out/'source.json').is_file(),180,'SAM3 model initialization')
        print(f'Replay order {ids}. Keep cell supervised, objects unchanged, empty grippers, exclusive control, E-stop ready. Confirm all paths reviewed.',flush=True)
        confirm('INSPECT')
        pe,re=errors(tf_matrix(buf,'world',CAM),cam[0])
        if pe>.005 or re>np.deg2rad(1): raise RuntimeError('Camera start changed after review')
        listener.unregister()
        jaw=state[PREFIX+'arm_b_gripper_width_joint']
        def finished(oid):
            p=a.out/'recognition.json'
            if not p.exists(): return False
            result=json.loads(p.read_text())
            if not any(row['object_id']==oid for row in result['results']) or not (a.out/f'object_{oid:02d}'/'result.json').is_file(): return False
            with (a.out/'scores.csv').open(newline='') as f:
                return any(int(row['object_id'])==oid and row['status']!='pending' for row in csv.DictReader(f))
        for s in report['segments']:
            label=s['label']; lo,hi=s['start_index'],s['end_index']; oid=s['object_id']
            if label.startswith('inspect_'): continue # actual wait replaces fixed dwell
            if child.poll() is not None: raise RuntimeError('SAM3 process stopped; no further movement')
            ts=(t[lo:hi+1]-t[lo])/.5; qs=q[lo:hi+1]
            def curve(elapsed): return np.array([np.interp(np.clip(elapsed,0,ts[-1]),ts,qs[:,j]) for j in range(6)])
            c.set_start(qs[0],jaw); c.acquire()
            print(f'Review swept path for {label}: confirm clearance, including both arms, fixtures, objects and cables. Do not proceed if clearance is uncertain.',flush=True)
            confirm('MOVE')
            if child.poll() is not None: raise RuntimeError('SAM3 process stopped; no further movement')
            print(f'Executing {label} ({ts[-1]:.1f} s)',flush=True)
            c.move(curve,float(ts[-1])); c.set_start(qs[-1],jaw); c.acquire()
            if label.startswith('descend_'):
                print(f'At object {oid}; waiting for saved SAM3 scores.',flush=True)
                wait_for(lambda:finished(oid),a.inference_timeout,f'object {oid} recognition')
                print(f'Object {oid} complete.',flush=True)
        result=json.loads((a.out/'recognition.json').read_text())
        if not result['complete']: raise RuntimeError('Incomplete recognition')
        print((a.out/'scores.csv').read_text(),flush=True)
        print('Complete; robot remains at final inspection pose.',flush=True)
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try: child.wait(timeout=5)
            except subprocess.TimeoutExpired: child.kill(); child.wait()
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('session','clusters','out'): p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--obstacles',type=Path,help='Legacy argument, unused; no collision screening')
    p.add_argument('--names',nargs='+',required=True); p.add_argument('--reviewed-sha256',required=True)
    p.add_argument('--urdf',type=Path,default=Path('urdf/cell_robotiq.urdf')); p.add_argument('--config',type=Path,default=Path('config.yaml'))
    p.add_argument('--inference-timeout',type=float,default=120.)
    a=p.parse_args(); a.names=[n.strip() for n in a.names]
    if not all(a.names) or len(set(a.names))!=len(a.names) or not np.isfinite(a.inference_timeout) or a.inference_timeout<=0: p.error('Invalid prompts or timeout')
    run(a)

if __name__=='__main__': main()
