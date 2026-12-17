"""Supervised scouting -> cluster localization -> close-view planning -> SAM3.

Run from robot_starter_bimanual with ROS and the SAM3 environment sourced.
Fresh scouting uses the existing reviewed SCAN workflow. Close-view acquisition
uses supervised replay, then offline SAM3 inference on the saved images.
"""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent


def command(module, *args):
    return [sys.executable, '-m', module, *map(str, args)]


def call(module, *args):
    cmd = command(module, *args)
    print('\n$ ' + shlex.join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


@contextmanager
def visualizer(module, *args):
    """Only for read-only RViz publishers; stop the child on leaving review."""
    cmd = command(module, *args)
    print('\n$ ' + shlex.join(cmd), flush=True)
    child = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL,
                             start_new_session=True)
    try:
        yield child
        if child.poll() is not None:
            raise RuntimeError(f'Visualization process exited ({child.returncode}); review not verified')
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGINT)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()


def gate(word, message):
    print(message, flush=True)
    if input(f'{word}: press Enter to continue (anything else aborts): ').strip() not in ('', word):
        raise RuntimeError('Operator cancelled')


def save_manifest(out, manifest):
    tmp = out / 'pipeline.json.tmp'
    tmp.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    tmp.replace(out / 'pipeline.json')


def read_candidates(clusters):
    import numpy as np
    meta = json.loads((clusters / 'objects.json').read_text())
    if meta['map_frame'] != 'world':
        raise ValueError('Expected world-frame cluster metadata')
    candidates = meta['objects']
    ids = [int(o['id']) for o in candidates]
    if not ids or min(ids) < 1 or len(set(ids)) != len(ids):
        raise ValueError('No valid, distinct object IDs; inspect localization results')
    for oid in ids:
        with np.load(clusters / f'object_{oid:02d}.npz', allow_pickle=False) as f:
            p = f['xyz']
            if (str(f['map_frame']) != 'world' or int(f['object_id']) != oid or
                p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all()):
                raise ValueError(f'Invalid cloud for cluster {oid}')
    if not (clusters / 'clusters.npz').is_file():
        raise FileNotFoundError(clusters / 'clusters.npz')
    return candidates


def validate_ids(chosen, available):
    ids = list(chosen)
    if not ids or len(set(ids)) != len(ids) or not set(ids).issubset(available):
        raise ValueError(f'Choose distinct IDs from {available}; got {ids}')
    return ids


def select_ids(candidates, requested, prompt_count):
    available = [int(o['id']) for o in candidates]
    print('\nLocalized candidates (not semantic identities):', flush=True)
    for o in candidates:
        print(f"  ID {o['id']}: {o['point_count']} points; world XY {o['centroid_xy']}; "
              f"extent (mm) {[round(x*1000, 1) for x in o['dimensions']]}" +
              ('; BOUNDARY FLAG' if o.get('boundary_touching') else ''), flush=True)
    if len(available) != prompt_count:
        print(f'{len(available)} candidates vs {prompt_count} prompts. '
              'No automatic deletion or one-to-one identity assignment.', flush=True)
    if requested is not None:
        return validate_ids(requested, available)
    raw = input('Enter cluster IDs to inspect, or ALL to inspect every candidate: ').strip()
    if raw.upper() == 'ALL':
        return available
    return validate_ids([int(x) for x in raw.replace(',', ' ').split()], available)


def plan_sequence(a, clusters, ids, fills, out):
    # The existing plan() supports a single visit too; its original CLI insists on >=2.
    # Calling the same entry point preserves calibrated FK, joint-limit checks, nearest
    # TCP ordering, vertical descent and the preview-only export.
    from tasks import inspect_sequence
    args = SimpleNamespace(clusters=clusters, object_ids=ids, min_fills=fills,
                           order='nearest', out=out, config=str(a.config),
                           camera_info_topic=a.camera_info_topic,
                           min_distance=.17, max_distance=.45, hover=.06,
                           dwell=2., urdf=str(a.urdf))
    inspect_sequence.plan(args)


def print_stops(session):
    import hashlib
    import numpy as np
    report = json.loads((session / 'sequence_plan.json').read_text())
    path = session / 'sequence_plan.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest() != report['sha256']:
        raise ValueError('Sequence hash mismatch')
    with np.load(path, allow_pickle=False) as f:
        ids = list(map(int, f['object_ids']))
        visits = f['visit_indices']
        if bool(f['collision_screened']):
            raise ValueError('Unexpected sequence format')
        if ids != report['object_order'] or len(ids) != len(visits):
            raise ValueError('Sequence visit metadata mismatch')
        for oid, idx in zip(ids, visits):
            print(f'  Object {oid}: camera world XYZ (m) '
                  f'{np.round(f["camera"][idx,:3,3], 5).tolist()}; '
                  f'Arm B joints (deg) {np.round(np.degrees(f["q"][idx]), 3).tolist()}')
    return report


def run(a):
    if not sys.stdin.isatty():
        raise RuntimeError('Interactive terminal required for reviews')
    names = a.names if a.names is not None else input('Target names (comma-separated): ').split(',')
    names = [n.strip() for n in names]
    if not names or not all(names) or len({n.casefold() for n in names}) != len(names):
        raise ValueError('Provide distinct, nonempty target names')
    for attr in ('out', 'urdf', 'config', 'reference', 'scan', 'clusters'):
        value = getattr(a, attr)
        if value is not None:
            setattr(a, attr, value.resolve())
    if not a.urdf.is_file() or not a.config.is_file():
        raise FileNotFoundError('Active URDF or config missing; run from repository root')
    if a.clusters is None and not a.reference.is_file():
        raise FileNotFoundError(f'Empty-workspace reference missing: {a.reference}')
    if a.scan is not None and not a.scan.is_dir():
        raise FileNotFoundError(a.scan)
    if a.clusters is not None and not a.clusters.is_dir():
        raise FileNotFoundError(a.clusters)
    a.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(names=names, status='running', stage='input',
                    source_mode='fresh' if a.capture else ('saved_scan' if a.scan else 'saved_clusters'),
                    reference=str(a.reference) if a.clusters is None else None,
                    collision_screened_inspection=False,
                    inspection_motion='supervised replay, capture first, offline inference',
                    parameters=dict(background_z_tolerance_m=a.z_tolerance, eps_m=a.eps,
                                    preferred_fill=.50, default_min_fill=a.min_fill))
    def stage(name, **extra):
        manifest.update(stage=name, **extra)
        save_manifest(a.out, manifest)
    stage('input')
    try:
        # Step 2: a new, explicitly authorized scout, or reuse existing observations.
        if a.capture:
            preview = a.out / 'scout_preview'
            raw = a.out / 'scan'
            stage('scout_preview', scan=str(raw))
            call('tasks.scout_workflow', 'preview', '--session', preview, '--urdf', a.urdf, '--current-arm-a')
            import numpy as np
            with np.load(preview / 'route.npz', allow_pickle=False) as f:
                frozen = dict(zip(f['state_names'].tolist(), f['state_values'].tolist()))
            stage('scout_preview', stationary_arm_a_rad=[float(frozen[f'sb_shoulder45_bimanual_arm_a_joint{i}']) for i in range(6)])
            with visualizer('tasks.scout_preview', '--session', preview, '--urdf', a.urdf, '--speed', 4):
                gate('REVIEWED', 'RViz: MarkerArray /scouting/trajectory_preview, fixed frame world.\n'
                     'Review every swept path including entry, stationary Arm A, obstacles and cables. '
                     'Do not move the robot during review.')
            stage('scout_capture')
            # Existing SCAN gate, feedback checks, taught poses and limits are unchanged.
            call('tasks.scout_workflow', 'capture', '--session', raw,
                 '--reviewed-session', preview, '--urdf', a.urdf, '--config', a.config, '--execute')
            a.scan = raw
        if a.clusters is None:
            stage('localization', scan=str(a.scan))
            analysis = a.out / 'analysis'
            call('tasks.scout_workflow', 'process', '--session', a.scan,
                 '--urdf', a.urdf, '--background-reference', a.reference,
                 '--background-z-tolerance', a.z_tolerance, '--eps', a.eps,
                 '--min-height', 0., '--method', 'dbscan', '--out', analysis)
            # Background reference is in world coordinates, not an Arm A image.
            # Stop on gross misalignment or missing coverage, without changing the reference.
            quality = json.loads((analysis / 'background_removed' / 'background_model.json').read_text())
            coverage = float(quality['reference_coverage_fraction'])
            plane_delta = float(quality['max_plane_height_difference_m'])
            stage('reference_check', reference_quality=dict(coverage=coverage, max_plane_height_difference_m=plane_delta))
            print(f'Reference check: coverage {coverage:.1%}, max plane difference {plane_delta*1000:.2f} mm', flush=True)
            if not math.isfinite(coverage) or not math.isfinite(plane_delta) or not .90 <= coverage <= 1. or not 0 <= plane_delta <= .015:
                raise RuntimeError('Reference compatibility check failed; inspect background maps and calibration before proceeding')
            print('Reference check passed (coarse consistency only); review clusters for residual background.', flush=True)
            a.clusters = analysis / 'objects'
        # Step 3: review spatial proposals; labels are not known yet.
        stage('cluster_review', clusters=str(a.clusters))
        candidates = read_candidates(a.clusters)
        with visualizer('perception.publish_map', '--input', a.clusters/'clusters.npz',
                        '--topic', '/scouting/pipeline_clusters'):
            print('RViz: PointCloud2 /scouting/pipeline_clusters; world, RGB8, Reliable, Transient Local.', flush=True)
            ids = select_ids(candidates, a.object_ids, len(names))
            gate('OBJECTS', f'Review selected cluster IDs {ids}. The scene must remain unchanged.')
        fills = a.min_fills if a.min_fills is not None else [a.min_fill]*len(ids)
        if len(fills) != len(ids):
            raise ValueError('--min-fills must match the selected IDs in input order')
        stage('inspection_plan', selected_ids=ids, minimum_fills=fills)
        inspection = a.out / 'inspection'
        plan_sequence(a, a.clusters, ids, fills, inspection)
        report = print_stops(inspection)
        stage('inspection_review', inspection=str(inspection), object_order=report['object_order'],
              sequence_sha256=report['sha256'])
        with visualizer('tasks.inspect_sequence', 'preview', '--session', inspection,
                        '--urdf', a.urdf, '--speed', 4):
            gate('VIEWS', 'RViz: MarkerArray /scouting/inspection_sequence_preview, fixed frame world.\n'
                 'Review framing and the complete swept paths. Physical execution requires separate clearance confirmations.')
        if a.plan_only:
            stage('inspection_reviewed', status='planned_only')
            return
        # Step 4: supervised acquisition, then offline recognition. No live inference gate.
        recognition = a.out / 'recognition'
        stage('recognition', recognition=str(recognition))
        call('tasks.execute_inspection', '--session', inspection, '--clusters', a.clusters,
             '--names', *names, '--out', recognition, '--reviewed-sha256', report['sha256'],
             '--urdf', a.urdf, '--config', a.config, '--frames', a.frames,
             '--depth-frames', a.depth_frames, '--table-z', a.table_z,
             *(['--skip-geometry'] if a.skip_geometry else []),
             *(['--skip-match'] if a.skip_match else []))
        result = json.loads((recognition / 'recognition.json').read_text())
        if not result.get('complete') or result.get('planned_order') != report['object_order']:
            stage('recognition', status='incomplete')
            print(f'Partial results retained at {recognition}', flush=True)
            return
        geometry_path = recognition/'geometry'/'geometry_result.json'
        geometry = json.loads(geometry_path.read_text()) if geometry_path.is_file() else None
        stage('complete', status='complete', scores=str(recognition/'scores.csv'),
              geometry=str(geometry_path) if geometry else None,
              geometry_status=geometry['status'] if geometry else 'skipped',
              duplicate_label_conflicts=result.get('duplicate_label_conflicts', {}))
        print('\nRecognition complete. Scores (provisional identities):', flush=True)
        print((recognition/'scores.csv').read_text())
    except BaseException as e:
        stage(manifest['stage'], status='interrupted' if isinstance(e, KeyboardInterrupt) else 'failed', error=str(e))
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--capture', action='store_true', help='Fresh taught scouting with existing review and SCAN confirmation')
    source.add_argument('--scan', type=Path, help='Reuse an existing four-view raw scout')
    source.add_argument('--clusters', type=Path, help='Reuse existing localized object proposals')
    p.add_argument('--names', nargs='+', help='Text prompts, quote multiword names; asked interactively if omitted')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--reference', type=Path, default=Path('scouting/reference/filtered/consensus.npz'))
    p.add_argument('--urdf', type=Path, default=Path('urdf/cell_robotiq.urdf'))
    p.add_argument('--config', type=Path, default=Path('config.yaml'))
    p.add_argument('--camera-info-topic', default='/arm_b_wrist_camera/zed_node/rgb/color/rect/image/camera_info')
    p.add_argument('--z-tolerance', type=float, default=.010)
    p.add_argument('--eps', type=float, default=.012)
    p.add_argument('--object-ids', nargs='+', type=int, help='Optional cluster IDs; otherwise choose after seeing localization')
    p.add_argument('--min-fill', type=float, default=.22, help='Common lower bound, planner still prefers ~50%% per axis')
    p.add_argument('--min-fills', nargs='+', type=float, help='Optional lower bound for each selected ID in input order')
    p.add_argument('--frames', type=int, default=3, help='RGB frames per close-up stop; infer after acquisition')
    p.add_argument('--depth-frames', type=int, default=15, help='Registered depth frames per stop; 0 disables depth')
    p.add_argument('--table-z', type=float, default=.082, help='Approximate table height in world (m)')
    p.add_argument('--skip-geometry', action='store_true', help='Recognition only')
    p.add_argument('--skip-match', action='store_true', help='Export features but skip expensive template matching')
    p.add_argument('--plan-only', action='store_true', help='Stop after inspection preview review; does not disable an explicitly requested fresh scout')
    a = p.parse_args()
    if not 1 <= a.frames <= 30:
        p.error('--frames must be between 1 and 30')
    if not (a.depth_frames==0 or 3<=a.depth_frames<=30) or not math.isfinite(a.table_z):
        p.error('--depth-frames must be 0 or 3..30; table height must be finite')
    if not all(math.isfinite(x) and x > 0 for x in (a.z_tolerance,a.eps)) or not all(math.isfinite(x) and 0 < x < .84 for x in [a.min_fill, *(a.min_fills or [])]):
        p.error('Invalid tolerance, epsilon or framing limits')
    if a.object_ids and a.min_fills and len(a.object_ids) != len(a.min_fills):
        p.error('--min-fills must correspond to --object-ids')
    try:
        run(a)
    except KeyboardInterrupt:
        print('\nInterrupted. Outputs retained; inspect robot before any further motion.', file=sys.stderr)
        raise SystemExit(130)


if __name__ == '__main__':
    main()
