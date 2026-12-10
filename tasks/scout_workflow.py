"""Two-stage scouting: supervised capture, then offline object processing.
Run from the robot_starter_bimanual root using the existing SAM3 environment.
"""
import argparse
import ast
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT / 'tasks/scout_workspace.py'
XY = (0.50, 1.30, 0.20, 1.50)
CAMERAS = ('arm_a_wrist_camera', 'arm_b_wrist_camera')
OLD_END = "    print('Four observations captured; processing. No automatic return.',flush=True)\n    process(a)"
NEW_END = "    if a.capture_only:\n        print('Four observations saved. Capture only; no processing or automatic return.', flush=True)\n        return\n" + OLD_END
OLD_PARSER = "            s.add_argument('--execute',action='store_true'); s.set_defaults(func=scan,views=None)"
NEW_PARSER = "            s.add_argument('--capture-only', action='store_true', help='Save captures without offline processing')\n" + OLD_PARSER


def patch_capture_only(source):
    """Only change the post-capture branch and add an explicit CLI flag."""
    if NEW_END in source and NEW_PARSER in source:
        return source
    if '--capture-only' in source or 'a.capture_only' in source:
        raise ValueError('Existing or partial capture-only implementation; inspect manually.')
    if source.count(OLD_END) != 1 or source.count(OLD_PARSER) != 1:
        raise ValueError('Unexpected scout_workspace.py version. No changes made.')
    updated = source.replace(OLD_END, NEW_END, 1).replace(OLD_PARSER, NEW_PARSER, 1)
    ast.parse(updated)
    return updated


def install(_):
    source = WORKSPACE.read_text()
    updated = patch_capture_only(source)
    if updated == source:
        print('Capture-only option already installed.')
        return
    backup = WORKSPACE.with_name('scout_workspace.py.pre_workflow.bak')
    with backup.open('x') as f:
        f.write(source)
    WORKSPACE.write_text(updated)
    print(f'Installed --capture-only in {WORKSPACE}; backup: {backup}')
    print('Taught poses, speed, controller, preview and normal scan behavior unchanged.')


def call(module, *args):
    cmd = [sys.executable, '-m', module, *map(str, args)]
    print('\n$ ' + shlex.join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def absolute(path):
    return Path(path).resolve()


def preview(a):
    extra = ['--current-arm-a'] if a.current_arm_a else []
    call('tasks.scout_workspace', 'scan', '--session', absolute(a.session), '--urdf', absolute(a.urdf), *extra)


def get_views(session, cameras=CAMERAS):
    # A preview contains only view_00; an interrupted run must not be treated as complete.
    views = [session / f'view_{i:02d}' for i in range(4)]
    actual = set(session.glob('view_*'))
    if actual != set(views) or not all(v.is_dir() for v in views):
        raise ValueError(f'{session}: expected exactly four capture directories view_00 through view_03')
    for view in views:
        for camera in cameras:
            file = view / f'{camera}.npz'
            if not file.is_file():
                raise FileNotFoundError(file)
    return views


def capture(a):
    if not a.execute:
        raise ValueError('Physical motion requires explicit --execute and the existing SCAN confirmation.')
    source = WORKSPACE.read_text()
    if NEW_END not in source or NEW_PARSER not in source:
        raise ValueError('Run python -m tasks.scout_workflow install first.')
    session = absolute(a.session)
    call('tasks.scout_workspace', 'scan', '--session', session,
         '--reviewed-session', absolute(a.reviewed_session), '--urdf', absolute(a.urdf),
         '--config', absolute(a.config), '--capture-only', '--execute')
    # The original scan returns without motion if SCAN is declined.
    if not session.exists():
        print('No capture session created. No processing started.')
        return
    get_views(session)
    print(f'Capture complete: {session}. Run the process subcommand separately.')


def process(a):
    import numpy as np
    session = absolute(a.session)
    cameras = ('arm_a_wrist_camera',) if a.arm_a_only else CAMERAS
    views = get_views(session, cameras)
    out = absolute(a.out) if a.out else session.with_name(session.name + '_analysis')
    urdf = absolute(a.urdf)
    if not urdf.is_file():
        raise FileNotFoundError(urdf)
    if out.exists():
        raise FileExistsError(f'{out} exists; choose a new --out to preserve previous results')
    if session == out or session in out.parents:
        raise ValueError('Choose an output directory outside the original capture directory')
    if not all(math.isfinite(x) for x in (a.robot_tolerance,a.max_height,a.min_height,a.radius,a.match_radius,a.min_area,a.voxel,a.resolution,a.eps,a.floor_height,a.floor_seed_height,a.floor_color_threshold)):
        raise ValueError('Parameters must be finite')
    if (a.robot_tolerance < 0 or not 0 <= a.min_height < a.max_height or
        min(a.radius,a.match_radius,a.min_area,a.voxel,a.resolution,a.eps) <= 0 or
        not 0 < a.floor_seed_height <= a.floor_height or a.floor_color_threshold <= 0 or
        (a.floor_rgb is not None and not all(0 <= v <= 255 for v in a.floor_rgb)) or
        a.min_samples < 1 or a.min_points < 1 or a.min_neighbors < 0 or not 1 <= a.min_views <= (4 if a.arm_a_only else 5) or not 0 <= a.gap_cells <= 5):
        raise ValueError('Invalid processing parameters')
    if a.reference_only and (a.background_reference or a.skip_floor_removal):
        raise ValueError('--reference-only cannot be combined with background comparison or --skip-floor-removal')
    if a.background_reference and a.skip_floor_removal:
        raise ValueError('--background-reference replaces floor removal; do not combine with --skip-floor-removal')
    if a.background_reference and not absolute(a.background_reference).is_file():
        raise FileNotFoundError(absolute(a.background_reference))
    if not all(math.isfinite(v) and v > 0 for v in (a.background_xy_radius, a.background_z_tolerance, a.background_color_threshold)):
        raise ValueError('Invalid background comparison settings')
    # Validate saved metadata before creating output. Nothing reads live TF or joint states.
    for view in views:
        for camera in cameras:
            file = view / f'{camera}.npz'
            with np.load(file, allow_pickle=False) as f:
                required = {'xyz','T_map_camera','state_names','state_values','map_frame'}
                if not required.issubset(f.files) or str(f['map_frame']) != 'world':
                    raise ValueError(f'{file}: missing world-frame capture metadata')
                if 'rgb' not in f.files:
                    raise ValueError(f'{file}: RGB missing; use captures from the RGB-enabled scout')
                if f['xyz'].ndim != 2 or f['xyz'].shape[1] != 3 or f['rgb'].shape != f['xyz'].shape:
                    raise ValueError(f'{file}: invalid XYZ/RGB shape')
    # Keep full vertical cell bounds initially; slice in floor-relative coordinates after RANSAC.
    out.mkdir(parents=True)
    manifest = dict(source=str(session), views=list(map(str,views)), urdf=str(urdf),
                    bounds_xy=list(XY), initial_z_bounds=[0,1.143], cameras=list(cameras),
                    parameters={k:getattr(a,k) for k in ('robot_tolerance','max_height','min_height','radius','min_neighbors','match_radius','min_views','min_area','voxel','resolution','gap_cells','method','eps','min_samples','min_points','cluster_source','floor_height','floor_seed_height','floor_color_threshold','floor_rgb','skip_floor_removal')},
                    status='running')
    def record():
        (out/'workflow.json').write_text(json.dumps(manifest, indent=2)+'\n')
    record()
    try:
        call('tasks.scout_workspace','process','--session',out,'--views',*views,
             '--urdf',urdf,'--bounds',*XY,0,1.143,'--robot-tolerance',a.robot_tolerance,
             '--voxel',a.voxel,'--resolution',a.resolution,'--max-height',a.max_height,
             '--cameras',*cameras)
        floor = out/'processed/floor_sliced.npz'
        call('tasks.filter_scout','--input',floor,'--views',*views,'--urdf',urdf,
             '--robot-tolerance',a.robot_tolerance,'--radius',a.radius,'--min-neighbors',a.min_neighbors,
             '--match-radius',a.match_radius,'--min-views',a.min_views,'--resolution',a.resolution,
             '--out',out/'filtered', *(['--arm-a-only'] if a.arm_a_only else []))
        cluster_input = out/'filtered'/f'{a.cluster_source}.npz'
        if a.reference_only:
            manifest['status'] = 'complete'
            manifest['reference_map'] = str(cluster_input)
            print(f'Empty-workspace reference saved: {cluster_input}')
            return
        if a.background_reference:
            call('tasks.subtract_background','--input',cluster_input,'--reference',absolute(a.background_reference),
                 '--xy-radius',a.background_xy_radius,'--z-tolerance',a.background_z_tolerance,
                 '--color-threshold',a.background_color_threshold,'--out',out/'background_removed')
            cluster_input = out/'background_removed/foreground.npz'
        elif not a.skip_floor_removal:
            extra = ['--floor-rgb', *a.floor_rgb] if a.floor_rgb is not None else []
            call('tasks.remove_floor','--input',cluster_input,'--out',out/'floor_removed',
                 '--floor-height',a.floor_height,'--seed-height',a.floor_seed_height,
                 '--color-threshold',a.floor_color_threshold,*extra)
            cluster_input = out/'floor_removed/foreground.npz'
        call('tasks.cluster_objects','cluster','--input',cluster_input,
             '--xy',*XY,'--resolution',a.resolution,'--min-height',a.min_height,
             '--max-height',a.max_height,'--min-area',a.min_area,'--gap-cells',a.gap_cells,
             '--method',a.method,'--eps',a.eps,'--min-samples',a.min_samples,'--min-points',a.min_points,
             '--out',out/'objects')
        meta = json.loads((out/'objects/objects.json').read_text())
        manifest['object_count'] = len(meta['objects'])
        manifest['status'] = 'complete'
    except BaseException as e:
        manifest['status'] = 'failed'
        manifest['error'] = str(e)
        raise
    finally:
        record()
    print(f'\nComplete: {manifest["object_count"]} object candidates in {out / "objects"}')
    if not manifest['object_count']:
        print('No candidates: inspect filtered maps and objects.json; clusters.npz may not exist.')
    print('Original full-view captures unchanged. Cropped/filtered maps are not collision maps.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command',required=True)
    i = sub.add_parser('install',help='Add capture-only option without replacing the scout script')
    i.set_defaults(func=install)
    for name,func in [('preview',preview),('capture',capture),('process',process)]:
        s = sub.add_parser(name)
        s.add_argument('--session',type=Path,required=True)
        s.add_argument('--urdf',type=Path,default=Path('urdf/cell_robotiq.urdf'))
        s.set_defaults(func=func)
        if name=='preview':
            s.add_argument('--current-arm-a', action='store_true', help='Use current Arm A for new preview')
        elif name=='capture':
            s.add_argument('--reviewed-session',type=Path,required=True)
            s.add_argument('--config',type=Path,default=Path('config.yaml'))
            s.add_argument('--execute',action='store_true')
        elif name=='process':
            s.add_argument('--out',type=Path)
            s.add_argument('--arm-a-only',action='store_true',help='Process four moving Arm A wrist captures only')
            for flag,default in [('robot-tolerance',.05),('max-height',.40),('min-height',0.0),('radius',.020),('match-radius',.015),('min-area',.001),('voxel',.005),('resolution',.01),('eps',.020)]:
                s.add_argument('--'+flag,type=float,default=default)
            for flag,default in [('min-neighbors',5),('min-views',2),('gap-cells',1),('min-samples',5),('min-points',50)]:
                s.add_argument('--'+flag,type=int,default=default)
            s.add_argument('--method',choices=['dbscan','xy'],default='dbscan')
            s.add_argument('--cluster-source',choices=['consensus','density'],default='consensus')
            s.add_argument('--floor-height',type=float,default=.015)
            s.add_argument('--floor-seed-height',type=float,default=.008)
            s.add_argument('--floor-color-threshold',type=float,default=12.)
            s.add_argument('--floor-rgb',type=int,nargs=3,metavar=('R','G','B'))
            s.add_argument('--reference-only',action='store_true',help='Build empty-workspace filtered reference without clustering')
            s.add_argument('--background-reference',type=Path,help='Measured empty-workspace filtered NPZ; replaces color-plane floor removal')
            s.add_argument('--background-xy-radius',type=float,default=.012)
            s.add_argument('--background-z-tolerance',type=float,default=.005)
            s.add_argument('--background-color-threshold',type=float,default=12.)
            s.add_argument('--skip-floor-removal',action='store_true',help='Compare with original geometry-only clustering')
    a = p.parse_args()
    a.func(a)

if __name__ == '__main__':
    main()
