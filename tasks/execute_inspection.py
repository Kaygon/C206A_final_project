"""Supervised replay of an existing inspection plan, capture RGB first, infer offline.
No IK/replanning, no software collision detection, no SAM3 during motion.
Requires on-site review of all paths and the existing hardware safety systems.
"""
import argparse
import hashlib
import json
import sys
import time
from collections import deque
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


def dump(path, data):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def capture_stop(node, controller, target, K, size, report, a, folder):
    """Save distinct, fresh RGB images with their own timestamped optical TF.

    No RGB subscription, TF listener or inference active during joint streaming.
    Pose settling and valid camera frames, not recognition, gate acquisition.
    """
    import rclpy
    from rclpy.time import Time
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image as ROSImage, CameraInfo
    from cv_bridge import CvBridge
    from tf2_ros import Buffer, TransformListener, TransformException
    from scipy.spatial.transform import Rotation
    from PIL import Image
    from tasks.inspect_sam3 import CAM, pose_error

    folder.mkdir(parents=True, exist_ok=False)
    queue = deque(maxlen=20)
    info = {}
    buf = Buffer()
    listener = TransformListener(buf, node)
    bridge = CvBridge()
    subscriptions = []
    saved = []
    anchor = None
    stable_since = None
    last_good = None
    last_saved = None
    latest_processed = -1
    deadline = time.monotonic() + a.capture_timeout
    next_log = 0.
    started_ns = node.get_clock().now().nanoseconds
    try:
        subscriptions.append(node.create_subscription(ROSImage, a.rgb_topic,
                                  queue.append, qos_profile_sensor_data))
        subscriptions.append(node.create_subscription(CameraInfo,
                                  report['camera_info_topic'],
                                  lambda m: info.update(msg=m), qos_profile_sensor_data))
        print(f'Acquiring {a.frames} fresh RGB frame(s); no SAM3 running.', flush=True)
        while rclpy.ok() and time.monotonic() < deadline and len(saved) < a.frames:
            rclpy.spin_once(node, timeout_sec=.02)
            controller.verify(initial=True)
            if time.monotonic() >= next_log:
                print(f'  Camera capture: {len(saved)}/{a.frames}; CameraInfo={"msg" in info}; queued RGB={len(queue)}', flush=True)
                next_log = time.monotonic() + 2.
            if 'msg' not in info or not queue:
                continue
            ci = info['msg']
            if ci.header.frame_id != CAM or (ci.width, ci.height) != size or not np.allclose(np.asarray(ci.p).reshape(3,4)[:,:3],K,atol=.1,rtol=0):
                raise RuntimeError('CameraInfo differs from reviewed camera calibration')
            # Process in timestamp order. Allow a short delay for image-time TF.
            m = queue[0]
            stamp = Time.from_msg(m.header.stamp)
            sn = stamp.nanoseconds
            age = (node.get_clock().now().nanoseconds - sn)*1e-9
            if sn <= latest_processed or sn < started_ns or sn <= 0 or age > .7:
                queue.popleft(); continue
            if age < -.05:
                queue.popleft(); continue
            if m.header.frame_id != CAM or (m.width,m.height) != size:
                raise RuntimeError('RGB frame or resolution differs from reviewed camera')
            try:
                tr = buf.lookup_transform('world', CAM, stamp).transform
            except TransformException:
                # Keep it queued until the matching TF arrives or the image expires.
                continue
            queue.popleft(); latest_processed = sn
            T = np.eye(4)
            T[:3,3] = [tr.translation.x, tr.translation.y, tr.translation.z]
            T[:3,:3] = Rotation.from_quat([tr.rotation.x,tr.rotation.y,tr.rotation.z,tr.rotation.w]).as_matrix()
            pe,re = pose_error(T,target)
            if pe > .008 or re > 2.:
                stable_since = anchor = last_good = None
                continue
            if (stable_since is None or last_good is None or sn-last_good > 350_000_000 or
                pose_error(T,anchor)[0] > .002 or pose_error(T,anchor)[1] > .5):
                stable_since = sn; anchor = T.copy()
            last_good = sn
            if sn-stable_since < 500_000_000 or (last_saved is not None and sn-last_saved < int(a.frame_interval*1e9)):
                continue
            rgb = bridge.imgmsg_to_cv2(m, desired_encoding='rgb8')
            if rgb.shape != (size[1],size[0],3):
                raise RuntimeError('Unexpected RGB array shape')
            frame = folder / f'frame_{len(saved):02d}'
            frame.mkdir()
            Image.fromarray(rgb).save(frame/'rgb.png', compress_level=1)
            dump(frame/'meta.json', dict(image_stamp_ns=sn, camera_world=T.tolist(), K=K.tolist(),
                 image_size=list(size), optical_frame=CAM, pose_error_m=pe, pose_error_deg=re))
            saved.append(frame.name); last_saved = sn
            dump(folder/'capture.json', dict(frames=saved, complete=len(saved)==a.frames))
            print(f'  Saved {frame / "rgb.png"}', flush=True)
            # Disk writes can delay callbacks; refresh feedback before continuing.
            controller.acquire()
        if len(saved) != a.frames:
            raise RuntimeError(f'RGB capture timed out ({len(saved)}/{a.frames} saved); no further movement')
        if a.depth_frames:
            from tasks.geometry_bridge import collect_depth
            # One depth burst aligned to the last RGB frame at this stationary stop.
            # Retain RGB if depth is unavailable; feedback checks still propagate.
            collect_depth(node, controller, buf, bridge, folder/saved[-1], a)
            controller.acquire()
    finally:
        for sub in subscriptions:
            node.destroy_subscription(sub)
        listener.unregister()
    return saved


def capture_route(a):
    import yaml, rclpy
    from rclpy.node import Node
    from rclpy.signals import SignalHandlerOptions
    from tf2_ros import Buffer, TransformListener
    from control.remaining_controller import RemainingController
    from motion_planning.robot_kinematics import RobotKinematics, errors
    from motion_planning.motion_limits import MotionLimits
    from tasks.inspect_object import BASE,CAM,PREFIX,tf_matrix,snapshot,check_state
    from tasks.inspect_sam3 import load_session

    d, report, state, names, ids = load_plan(a.session,a.urdf,a.reviewed_sha256)
    _, _, poses, K, size, _ = load_session(a.session,a.clusters)
    if a.out.exists(): raise FileExistsError('Use a fresh --out for capture, or --infer-only to reuse saved images')
    if not sys.stdin.isatty(): raise RuntimeError('Interactive supervised terminal required')
    t,q,cam=d['time'],d['q'],d['camera']
    limits=MotionLimits(.15,.30,.5)
    model=RobotKinematics(a.urdf,BASE,'arm_b_tcp'); limits.check_urdf(a.urdf,names)
    if names!=list(model.names) or np.any(q<model.lower) or np.any(q>model.upper):
        raise ValueError('Joint limits/names mismatch')
    with a.config.open() as f: cfg=yaml.safe_load(f)['arms']
    a.out.mkdir(parents=True,exist_ok=False)
    manifest=dict(sequence=str(a.session.resolve()),sequence_sha256=a.reviewed_sha256,
                  clusters=str(a.clusters.resolve()),names=a.names,planned_order=ids,
                  frames_per_object=a.frames,depth_frames_requested=a.depth_frames,complete=False,captured_ids=[])
    dump(a.out/'capture_manifest.json',manifest)
    print('Capture phase: no SAM3 model loading or inference until physical acquisition ends.',flush=True)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node=Node('inspection_capture_execute'); listener=None
    try:
        c=RemainingController(node,cfg,state); c.max_rate=limits.execution_velocity; c.acquire_s=.5
        buf=Buffer(); listener=TransformListener(buf,node)
        check_state(state,snapshot(node,c)); c.acquire()
        W=tf_matrix(buf,'world',BASE); T=tf_matrix(buf,'world',CAM)
        pe,re=errors(T,cam[0])
        if pe>.005 or re>np.deg2rad(1): raise RuntimeError('Camera start differs from reviewed plan; no motion')
        offset=np.linalg.inv(W@model.fk(q[0]))@T
        predicted=W@np.asarray([model.fk(v) for v in q])@offset
        if any(p>.005 or r>np.deg2rad(1) for p,r in (errors(u,v) for u,v in zip(predicted,cam))):
            raise RuntimeError('Saved camera path differs from live calibration')
        def confirm(phrase):
            if c.active: raise RuntimeError('Cannot authorize while external control is active')
            print(f'{phrase}: press Enter to authorize; anything else aborts:',flush=True)
            if input().strip() not in ('',phrase): raise RuntimeError('Operator aborted; no further motion')
            c.acquire()
        print(f'Replay order {ids}. Confirm all swept paths physically clear, including previously flagged regions, both arms, fixtures and cables. Keep cell supervised, hardware safety enabled, exclusive control and E-stop ready.',flush=True)
        confirm('INSPECT')
        pe,re=errors(tf_matrix(buf,'world',CAM),cam[0])
        if pe>.005 or re>np.deg2rad(1): raise RuntimeError('Camera start changed after review')
        listener.unregister(); listener=None
        jaw=state[PREFIX+'arm_b_gripper_width_joint']
        for s in report['segments']:
            label=s['label']; lo,hi=s['start_index'],s['end_index']; oid=s['object_id']
            if label.startswith('inspect_'): continue
            ts=(t[lo:hi+1]-t[lo])/.5; qs=q[lo:hi+1]
            def curve(elapsed):
                return np.array([np.interp(np.clip(elapsed,0,ts[-1]),ts,qs[:,j]) for j in range(6)])
            c.set_start(qs[0],jaw); c.acquire()
            print(f'Review clearance for {label}. Do not proceed if physical clearance is uncertain.',flush=True)
            confirm('MOVE')
            print(f'Executing {label} ({ts[-1]:.1f} s)',flush=True)
            c.move(curve,float(ts[-1])); c.set_start(qs[-1],jaw); c.acquire()
            if label.startswith('descend_'):
                print(f'At object {oid}; capturing images (no inference).',flush=True)
                capture_stop(node,c,poses[ids.index(oid)],K,size,report,a,a.out/f'object_{oid:02d}'/'captures')
                c.acquire()
                manifest['captured_ids'].append(oid)
                dump(a.out/'capture_manifest.json',manifest)
        manifest['complete']=manifest['captured_ids']==ids
        dump(a.out/'capture_manifest.json',manifest)
        print('All close-up images saved. Robot motion finished; remains at final pose.',flush=True)
    finally:
        if listener is not None: listener.unregister()
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


def aggregate_scores(frame_scores, names):
    """Median over all frames; an absent associated detection counts as zero.
    Preserve None if the prompt had no associated detection in any frame.
    Scores are not probabilities; raw per-frame scores are retained separately.
    """
    return {n: (float(np.median([s[n] if s[n] is not None else 0. for s in frame_scores]))
                if any(s[n] is not None for s in frame_scores) else None) for n in names}


def infer_saved(a):
    from PIL import Image
    from tasks.inspect_sam3 import CAM, load_session, Recognizer, projection, pose_error, decision, write_summary
    report,ids,poses,K,size,clouds=load_session(a.session,a.clusters)
    manifest=json.loads((a.out/'capture_manifest.json').read_text())
    if manifest['sequence_sha256']!=report['sha256'] or manifest['planned_order']!=ids or Path(manifest['clusters']).resolve()!=a.clusters.resolve():
        raise ValueError('Capture manifest differs from supplied sequence/clusters')
    if not manifest['captured_ids']:
        raise RuntimeError('No completed captures available for inference')
    print('Offline inference: loading SAM3 once. No robot commands or live camera waiting.',flush=True)
    recognizer=Recognizer(a.inference_threshold)
    results={}; write_summary(a.out,ids,a.names,results)
    attempt=f'inference_{time.time_ns()}'
    dump(a.out/'source.json',dict(sequence=str(a.session.resolve()),sequence_sha256=report['sha256'],
         clusters=str(a.clusters.resolve()),names=a.names,mode='offline_saved_rgb',aggregation='median; missing=0 unless all missing',inference_run=attempt))
    for oid in manifest['captured_ids']:
        root=a.out/f'object_{oid:02d}'
        cap=root/'captures'
        capture=json.loads((cap/'capture.json').read_text())
        if not capture['complete']: raise ValueError(f'Incomplete capture for object {oid}')
        run=root/attempt; run.mkdir(exist_ok=False)
        frames=[]
        for name in capture['frames']:
            src=cap/name; m=json.loads((src/'meta.json').read_text()); T=np.asarray(m['camera_world'],float)
            if m['optical_frame']!=CAM or tuple(m['image_size'])!=size or not np.allclose(m['K'],K,atol=.1,rtol=0) or T.shape!=(4,4) or not np.isfinite(T).all():
                raise ValueError('Saved image calibration differs from inspection plan')
            pe,re=pose_error(T,poses[ids.index(oid)])
            if pe>.008 or re>2.: raise ValueError('Saved image pose differs from inspection stop')
            rgb=np.asarray(Image.open(src/'rgb.png').convert('RGB'))
            if rgb.shape!=(size[1],size[0],3): raise ValueError('Saved RGB shape mismatch')
            dest=run/name; dest.mkdir()
            print(f'Object {oid}, {name}: querying {a.names}',flush=True)
            try:
                roi,pix,near=projection(clouds[oid],T,K,*size,a.crop_padding)
            except ValueError as exc:
                print(f'  Invalid cluster projection: {exc}',flush=True)
                frames.append(dict(frame=name,scores={n:None for n in a.names},error=str(exc),capture=str(src),image_stamp_ns=m['image_stamp_ns']))
                continue
            scores,detail=recognizer.infer(rgb,roi,pix,near,a.names,a,dest)
            frames.append(dict(frame=name,scores=scores,prompts=detail,crop_xyxy=list(roi),capture=str(src),output=str(dest),image_stamp_ns=m['image_stamp_ns']))
            dump(dest/'result.json',frames[-1])
        if not frames: raise ValueError(f'No saved frames for object {oid}')
        scores=aggregate_scores([f['scores'] for f in frames],a.names)
        row=dict(object_id=oid,scores=scores,decision=decision(scores,a.accept_score,a.min_margin),
                 frames=frames,frames_count=len(frames),inference_run=attempt)
        dump(root/'result.json',row); results[oid]=row
        write_summary(a.out,ids,a.names,results)
        print(f'Object {oid}: {row["decision"]}; scores saved.',flush=True)
    print((a.out/'scores.csv').read_text(),flush=True)
    print('Offline inference complete.' if len(results)==len(ids) else 'Partial recognition: uncaptured objects remain pending.',flush=True)


def main():
    from tasks.inspect_sam3 import RGB
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('session','clusters','out'): p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--names',nargs='+',required=True)
    p.add_argument('--reviewed-sha256',help='Required for physical capture; not for offline inference')
    p.add_argument('--urdf',type=Path,default=Path('urdf/cell_robotiq.urdf'))
    p.add_argument('--config',type=Path,default=Path('config.yaml'))
    modes=p.add_mutually_exclusive_group(); modes.add_argument('--infer-only',action='store_true'); modes.add_argument('--capture-only',action='store_true')
    p.add_argument('--frames',type=int,default=3); p.add_argument('--frame-interval',type=float,default=.3)
    p.add_argument('--capture-timeout',type=float,default=20.); p.add_argument('--rgb-topic',default=RGB)
    from tasks.geometry_bridge import DEPTH
    p.add_argument('--depth-topic',default=DEPTH)
    p.add_argument('--depth-frames',type=int,default=15,help='Registered depth frames per stop; 0 disables depth')
    p.add_argument('--depth-timeout',type=float,default=8.)
    p.add_argument('--skip-geometry',action='store_true')
    p.add_argument('--skip-match',action='store_true',help='Export geometry and features, skip expensive matching')
    p.add_argument('--table-z',type=float,default=.082,help='Approximate world table height for existing matcher (m)')
    p.add_argument('--geometry-out',type=Path,help='Optional separate geometry output directory')
    p.add_argument('--inference-threshold',type=float,default=.1); p.add_argument('--accept-score',type=float,default=.3)
    p.add_argument('--min-margin',type=float,default=.1); p.add_argument('--min-coverage',type=float,default=.25)
    p.add_argument('--min-inside',type=float,default=.6); p.add_argument('--crop-padding',type=float,default=.3)
    a=p.parse_args(); a.names=[n.strip() for n in a.names]
    if not all(a.names) or len(set(a.names))!=len(a.names): p.error('Distinct nonempty prompts required')
    if not a.infer_only and not a.reviewed_sha256: p.error('--reviewed-sha256 is required for capture')
    vals=[a.frame_interval,a.capture_timeout,a.inference_threshold,a.accept_score,a.min_margin,a.min_coverage,a.min_inside,a.crop_padding]
    if not np.isfinite(vals).all() or not 1<=a.frames<=30 or a.frame_interval<=0 or a.capture_timeout<=0 or not 0<a.inference_threshold<=a.accept_score<=1 or not all(0<=x<=1 for x in vals[4:]): p.error('Invalid capture/inference parameters')
    if not (a.depth_frames==0 or 3<=a.depth_frames<=30) or not np.isfinite([a.depth_timeout,a.table_z]).all() or a.depth_timeout<=0:
        p.error('--depth-frames must be 0 or 3..30; depth timeout must be positive')
    if not a.infer_only: capture_route(a)
    if not a.capture_only:
        infer_saved(a)
        if not a.skip_geometry:
            from tasks.geometry_bridge import analyze
            out = a.geometry_out or a.out/'geometry'
            if a.geometry_out is None and out.exists():
                out = a.out/f'geometry_{time.time_ns()}'
            analyze(a.out, out, table_z=a.table_z, skip_match=a.skip_match)


if __name__=='__main__': main()
