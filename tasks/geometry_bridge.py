"""Read-only bridge from scouting recognition to existing calibration geometry.
No robot commands, shared calibration writes, or changes to the original algorithms.
"""
import argparse
import json
import time
import warnings
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np

DEPTH = '/arm_b_wrist_camera/zed_node/depth/depth_registered'


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def median_depth(frames):
    """Depth in metres. Missing stays NaN; retain support and robust spread."""
    if not frames:
        raise ValueError('No depth frames')
    h, w = frames[0].shape
    depth = np.full((h, w), np.nan, np.float32)
    mad = depth.copy()
    count = np.zeros((h, w), np.uint16)
    # Bound temporary allocations on the Jetson.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for y in range(0, h, 64):
            sl = slice(y, min(y+64, h))
            x = np.stack([f[sl] for f in frames])
            count[sl] = np.isfinite(x).sum(axis=0)
            med = np.nanmedian(x, axis=0)
            depth[sl] = med
            mad[sl] = np.nanmedian(np.abs(x-med), axis=0)
    return depth, count, mad


def collect_depth(node, controller, buffer, bridge, frame, a):
    """While stationary, collect registered depth near the last saved RGB pose.
    Does not subscribe or run inference during joint streaming. Missing depth
    is reported, never invented or used to block the RGB recognition pipeline.
    """
    import rclpy
    from rclpy.time import Time
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from tf2_ros import TransformException
    from scipy.spatial.transform import Rotation
    from tasks.inspect_sam3 import pose_error

    meta = read_json(frame/'meta.json')
    T = np.asarray(meta['camera_world'], float)
    width, height = meta['image_size']
    optical = meta['optical_frame']
    queue = deque(maxlen=8)
    frames, stamps, errors = [], [], []
    rejected = dict(frame_or_size=0, encoding=0, stale=0, pose=0, empty=0)
    deadline = time.monotonic() + a.depth_timeout
    started = node.get_clock().now().nanoseconds
    latest = started-1
    sub = node.create_subscription(Image, a.depth_topic, queue.append, qos_profile_sensor_data)
    print(f'  Acquiring up to {a.depth_frames} registered depth frames at the saved RGB pose.', flush=True)
    try:
        while rclpy.ok() and time.monotonic() < deadline and len(frames) < a.depth_frames:
            rclpy.spin_once(node, timeout_sec=.02)
            controller.verify(initial=True)
            if not queue:
                continue
            m = queue[0]
            stamp = Time.from_msg(m.header.stamp)
            sn = stamp.nanoseconds
            age = (node.get_clock().now().nanoseconds-sn)*1e-9
            if sn <= latest or sn < started or not -.05 <= age <= .7:
                queue.popleft(); rejected['stale'] += 1; continue
            if m.header.frame_id != optical or (m.width, m.height) != (width, height):
                queue.popleft(); rejected['frame_or_size'] += 1; continue
            if m.encoding not in ('32FC1', '16UC1'):
                queue.popleft(); rejected['encoding'] += 1; continue
            try:
                tr = buffer.lookup_transform('world', optical, stamp).transform
            except TransformException:
                continue
            queue.popleft(); latest = sn
            Td = np.eye(4)
            Td[:3, 3] = [tr.translation.x, tr.translation.y, tr.translation.z]
            Td[:3, :3] = Rotation.from_quat([tr.rotation.x, tr.rotation.y, tr.rotation.z, tr.rotation.w]).as_matrix()
            pe, re = pose_error(Td, T)
            if pe > .001 or re > .2:
                rejected['pose'] += 1; continue
            try:
                depth = bridge.imgmsg_to_cv2(m, desired_encoding='passthrough').astype(np.float32)
            except Exception:
                rejected['encoding'] += 1; continue
            if depth.shape != (height, width):
                rejected['frame_or_size'] += 1; continue
            if m.encoding == '16UC1':
                depth *= .001
            depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
            if not np.isfinite(depth).any():
                rejected['empty'] += 1; continue
            frames.append(depth); stamps.append(sn); errors.append([float(pe), float(re)])
    finally:
        node.destroy_subscription(sub)

    # Three independent frames are the minimum for a useful median.
    status = dict(requested=a.depth_frames, received=len(frames), topic=a.depth_topic,
                  timestamps_ns=stamps, pose_errors_m_deg=errors, rejected=rejected,
                  rgb_stamp_ns=meta['image_stamp_ns'], units='m',
                  registration='same optical frame and dimensions; registered topic; stationary pose')
    if len(frames) < 3:
        status.update(status='unavailable')
        write_json(frame/'depth_meta.json', status)
        print(f'  Depth unavailable: {len(frames)} valid frames; retaining RGB. {rejected}', flush=True)
        return status
    depth, count, mad = median_depth(frames)
    np.save(frame/'depth.npy', depth)
    np.save(frame/'depth_valid_count.npy', count)
    np.save(frame/'depth_mad.npy', mad)
    status.update(status='complete' if len(frames)==a.depth_frames else 'partial',
                  valid_fraction=float(np.isfinite(depth).mean()))
    write_json(frame/'depth_meta.json', status)
    print(f"  Saved depth: {len(frames)} frames, valid {status['valid_fraction']:.1%}", flush=True)
    return status


def export_capture(row, recognition, out):
    """Choose the actual RGB frame to which registered depth belongs.
    Never apply a mask from a different viewpoint or fabricate a depth map.
    """
    import cv2
    import yaml
    import shutil

    label = row['decision']['label']
    oid = int(row['object_id'])
    candidates = []
    for item in row.get('frames', []):
        if not item.get('output') or item.get('scores', {}).get(label) is None:
            continue
        # Paths in old recognition JSON may be relative to the repository root;
        # reconstruct under the supplied recognition root to support moved runs.
        src = recognition/f'object_{oid:02d}'/'captures'/item['frame']
        dest = recognition/f'object_{oid:02d}'/row['inference_run']/item['frame']
        if not (src/'depth.npy').is_file() or not (src/'depth_meta.json').is_file():
            continue
        prompt = item['prompts'][label]['index']
        mask_path = dest/f'prompt_{prompt:02d}_best_full_mask.png'
        if mask_path.is_file():
            candidates.append((float(item['scores'][label]), src, mask_path))
    if not candidates:
        raise ValueError('No registered depth and associated SAM3 mask for the same RGB frame')
    score, src, mask_path = max(candidates, key=lambda x:x[0])
    m = read_json(src/'meta.json')
    dm = read_json(src/'depth_meta.json')
    if dm['rgb_stamp_ns'] != m['image_stamp_ns'] or dm['status'] not in ('complete','partial'):
        raise ValueError('Depth metadata does not match RGB')
    depth = np.load(src/'depth.npy', allow_pickle=False)
    bgr = cv2.imread(str(src/'rgb.png'))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    K, T = np.asarray(m['K'], float), np.asarray(m['camera_world'], float)
    w,h = m['image_size']
    if bgr is None or mask is None or depth.shape != (h,w) or bgr.shape[:2] != depth.shape or mask.shape != depth.shape:
        raise ValueError('RGB/depth/mask size mismatch')
    if K.shape != (3,3) or T.shape != (4,4) or not np.isfinite(K).all() or not np.isfinite(T).all() or min(K[0,0],K[1,1]) <= 0:
        raise ValueError('Invalid camera calibration')
    mask = mask > 127
    valid = np.isfinite(depth) & (depth > 0)
    if not mask.any() or not (mask & valid).any():
        raise ValueError('No measured depth on segmented object')
    # Keep the whole depth image for table-plane fitting. Only the auxiliary
    # point cloud is masked; no point-cloud fusion or hole filling.
    folder = out/f'object_{oid:02d}'
    folder.mkdir()
    shutil.copyfile(src/'rgb.png', folder/'rgb.png')
    np.save(folder/'depth.npy', depth)
    for name in ('depth_valid_count.npy','depth_mad.npy','depth_meta.json'):
        if (src/name).is_file():
            shutil.copyfile(src/name, folder/name)
    cv2.imwrite(str(folder/'sam3_mask.png'), mask.astype(np.uint8)*255)
    meta = dict(camera='arm_b_wrist_camera', optical_frame=m['optical_frame'],
                width=w, height=h, K=K.tolist(), T_world_optical=T.tolist(),
                depth_frames=dm['received'], image_stamp_ns=m['image_stamp_ns'])
    (folder/'meta.yaml').write_text(yaml.safe_dump(meta, sort_keys=False))
    v,u = np.nonzero(mask & valid)
    z = depth[v,u]
    p = np.column_stack(((u-K[0,2])*z/K[0,0], (v-K[1,2])*z/K[1,1], z))
    xyz = p @ T[:3,:3].T + T[:3,3]
    rgb = bgr[v,u,::-1].copy()
    np.savez_compressed(folder/'closeup_cloud.npz', xyz=xyz.astype(np.float32), rgb=rgb,
                        map_frame='world', object_id=oid)
    info = dict(object_id=oid,label=label,frame=src.name,score=score,
                valid_depth_fraction=float(valid.mean()),
                mask_depth_coverage=float((mask & valid).sum()/mask.sum()),
                points=len(xyz), folder=str(folder.resolve()))
    write_json(folder/'export.json', info)
    return folder, info


def analyze(recognition, out, cover_name='engine cover', engine_name='engine',
            table_z=.082, skip_match=False):
    """Export unique provisional labels; run unchanged colleague functions.
    Output is diagnostic only, not an authorized placement pose.
    """
    import cv2
    import yaml
    # These scripts use sibling absolute imports, as when run from calibration/.
    import sys
    calibration_dir = str(Path(__file__).resolve().parents[1]/'calibration')
    if calibration_dir not in sys.path:
        sys.path.insert(0, calibration_dir)
    import cover_template, scan_fixture, fixture_match

    recognition = Path(recognition).resolve()
    out = Path(out).resolve()
    summary = read_json(recognition/'recognition.json')
    out.mkdir(parents=True, exist_ok=False)
    result = dict(status='partial', recognition=str(recognition), objects=[],
                  errors=[], matching=None, table_z_m=table_z,
                  note='Diagnostic geometry only; no shared calibration/template writes. Depth rim height may be biased.')
    exports = {}
    def record_error(stage, exc):
        result['errors'].append(dict(stage=stage,error=str(exc)))
        print(f'Geometry {stage}: {exc}', flush=True)
    conflicts = summary.get('duplicate_label_conflicts', {})
    for row in summary.get('results', []):
        d = row['decision']; label = d.get('label')
        if d.get('status') != 'provisional' or not label or label in conflicts:
            continue
        try:
            folder, info = export_capture(row, recognition, out)
            exports[label] = folder
            result['objects'].append(info)
        except Exception as exc:
            record_error(f"object_{row['object_id']}", exc)
    write_json(out/'geometry_result.json', result)
    if not {cover_name, engine_name}.issubset(set(summary.get('prompts', []))):
        result['status'] = 'exported' if exports and not result['errors'] else 'partial'
        result['note'] += ' Engine/cover matching requires both configured prompts.'
        write_json(out/'geometry_result.json', result)
        return result

    template = None
    if cover_name in exports:
        folder = exports[cover_name]
        try:
            meta, depth, bgr = cover_template.load_capture(str(folder))
            mask = cv2.imread(str(folder/'sam3_mask.png'), cv2.IMREAD_GRAYSCALE)>127
            if (np.isfinite(depth) & ~mask).sum() < 2000:
                raise ValueError('Too little surrounding depth for a table-plane estimate')
            r = cover_template.measure(depth, np.asarray(meta['K']), mask=mask)
            template = {k:r[k] for k in ('length_mm','width_mm','thickness_mm','area_mm2','outline_mm','holes')}
            template['T_world_cover_at_capture'] = (np.asarray(meta['T_world_optical']) @ r['T_opt_template']).tolist()
            template['frame'] = 'origin at top-face area centroid, x long axis, z up'
            template['source'] = str(folder)
            (folder/'template.yaml').write_text(yaml.safe_dump(template, sort_keys=False))
            cv2.imwrite(str(folder/'template.png'), cover_template.draw_template(template))
            result['cover'] = template
        except (Exception, SystemExit) as exc:
            template = None
            record_error('cover_template', exc)
    else:
        record_error('cover_template', 'No unique recognized cover with RGB-D')

    if engine_name in exports:
        folder = exports[engine_name]
        try:
            meta, depth, bgr = cover_template.load_capture(str(folder))
            mask = cv2.imread(str(folder/'sam3_mask.png'), cv2.IMREAD_GRAYSCALE)>127
            v,u = np.nonzero(mask)
            pad = max(10, int(.05*max(np.ptp(u),np.ptp(v))))
            box = (max(0,int(u.min())-pad),max(0,int(v.min())-pad),
                   min(mask.shape[1],int(u.max())+pad+1),min(mask.shape[0],int(v.max())+pad+1))
            result['engine_roi_xyxy'] = list(box)
            if (np.isfinite(depth) & ~mask).sum() < 2000:
                raise ValueError('Too little surrounding depth for a table-plane estimate')
            r = scan_fixture.detect_fixture(depth, np.asarray(meta['K']), box=box)
            T = np.asarray(meta['T_world_optical'])
            holes = np.asarray(r['holes']).reshape(-1,3)
            holes_world = holes @ T[:3,:3].T + T[:3,3]
            result['engine_features'] = dict(holes_world_m=holes_world.tolist(),
                    holes_px=np.asarray(r['holes_px']).tolist(), rim_rms_mm=float(r['rim_rms_mm']),
                    rim_normal_world=(T[:3,:3] @ r['n_rim']).tolist(), box=list(box))
            cv2.imwrite(str(folder/'fixture_features.jpg'), scan_fixture.draw(bgr,r))
        except (Exception, SystemExit) as exc:
            record_error('scan_fixture', exc)
        if template is not None and not skip_match:
            try:
                meta, depth, bgr = cover_template.load_capture(str(folder))
                # Same default search parameters as the original matcher.
                # Direct function call deliberately bypasses CLI --save/touch-off writes.
                args = SimpleNamespace(res=.5, step=2., shrink_mm=1.5, hole_weight=3.,
                    clip_mm=6., canny=[40,120], engine_min_mm=30., table_z=table_z,
                    rim_percentile=75., rim_mm=None, max_hole_res=2.)
                start = time.perf_counter()
                r = fixture_match.match(meta, depth, bgr, template, args)
                cv2.imwrite(str(out/'match.jpg'), r['debug'])
                score = float(r['score_mm'])
                result['matching'] = dict(T_world_fixture_depth=np.asarray(r['T_world']).tolist(),
                    score_mm=score, theta_deg=float(r['theta_deg']), rim_mm=float(r['rim_mm']),
                    hole_res_mm=None if r['hole_res'] is None else np.asarray(r['hole_res']).tolist(),
                    elapsed_s=time.perf_counter()-start, z_source='depth_unverified',
                    status='review' if score<=1.5 else 'poor_match')
            except (Exception, SystemExit) as exc:
                record_error('fixture_match', exc)
    else:
        record_error('scan_fixture', 'No unique recognized engine with RGB-D')
    if (template is not None and 'engine_features' in result and
        (skip_match or (result['matching'] and result['matching']['status']=='review')) and
        not result['errors']):
        result['status'] = 'review'
    write_json(out/'geometry_result.json', result)
    print(f"Geometry {result['status']}: {out/'geometry_result.json'}", flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recognition', type=Path, required=True)
    p.add_argument('--out', type=Path)
    p.add_argument('--cover-name', default='engine cover')
    p.add_argument('--engine-name', default='engine')
    p.add_argument('--table-z', type=float, default=.082)
    p.add_argument('--skip-match', action='store_true')
    a = p.parse_args()
    if not np.isfinite(a.table_z):
        p.error('--table-z must be finite')
    analyze(a.recognition, a.out or a.recognition/'geometry', a.cover_name,
            a.engine_name, a.table_z, a.skip_match)


if __name__ == '__main__':
    main()
