"""Compare depth-only vs color-assisted object proposals on saved scout maps.
No live ROS, robot motion, or changes to inputs. Run from repository root.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

XY = (0.50, 1.30, 0.20, 1.50)
ROOT = Path(__file__).resolve().parents[1]


def call(module, *args):
    cmd = [sys.executable, '-m', module, *map(str, args)]
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--analysis', type=Path, required=True, help='Existing directory containing filtered/*.npz')
    p.add_argument('--out', type=Path, required=True, help='New directory for comparison results')
    p.add_argument('--source', nargs='+', choices=['density', 'consensus'], default=['consensus'])
    p.add_argument('--color-thresholds', nargs='+', type=float, default=[12, 18])
    p.add_argument('--eps', nargs='+', type=float, default=[.012, .020])
    p.add_argument('--floor-height', type=float, default=.015)
    p.add_argument('--seed-height', type=float, default=.008)
    p.add_argument('--min-points', type=int, default=50)
    p.add_argument('--min-samples', type=int, default=5)
    p.add_argument('--legacy-baseline', action='store_true', help='Also reproduce earlier XY method at 8 mm for comparison only')
    a = p.parse_args()
    analysis, out = a.analysis.resolve(), a.out.resolve()
    if out.exists() or out == analysis or analysis in out.parents:
        p.error('Choose a new output directory outside the input analysis')
    if not all(np.isfinite(v) and v > 0 for v in [*a.eps, *a.color_thresholds, a.floor_height, a.seed_height]) or a.seed_height > a.floor_height or min(a.min_samples, a.min_points) < 1:
        p.error('Invalid parameters')
    sources = list(dict.fromkeys(a.source))
    eps_values = list(dict.fromkeys(a.eps))
    colors = list(dict.fromkeys(a.color_thresholds))
    for source in sources:
        f = analysis/'filtered'/f'{source}.npz'
        with np.load(f, allow_pickle=False) as data:
            if not {'xyz','rgb','plane','bounds_xy','map_frame'}.issubset(data.files):
                raise ValueError(f'{f}: missing XYZ/RGB/plane metadata')
            bounds = data['bounds_xy']
            if not (bounds[0] <= XY[0] < XY[1] <= bounds[1] and bounds[2] <= XY[2] < XY[3] <= bounds[3]):
                raise ValueError(f'{f}: does not cover the configured workspace')
    out.mkdir(parents=True)
    rows = []
    fields = ['source','mode','delta_e','eps_m','min_height_m','input_points','floor_removed_points','candidate_count','boundary_count','largest_points','largest_area_m2','largest_bbox_m','below_min_height_points','output','status']
    def record():
        with (out/'comparison.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    def run(source, path, mode, threshold, eps, min_height, removed, dest):
        row = dict(source=source,mode=mode,delta_e=threshold,eps_m=eps,min_height_m=min_height,floor_removed_points=removed,output=str(dest),status='running')
        rows.append(row)
        try:
            with np.load(path, allow_pickle=False) as data:
                row['input_points'] = len(data['xyz'])
            method = 'xy' if mode == 'legacy_xy' else 'dbscan'
            call('tasks.cluster_objects','cluster','--input',path,'--xy',*XY,'--method',method,
                 '--eps',eps or .020,'--min-samples',a.min_samples,'--min-points',a.min_points,
                 '--min-height',min_height,'--max-height',.40,'--min-area',.001,'--resolution',.01,'--gap-cells',1,'--out',dest)
            meta = json.loads((dest/'objects.json').read_text())
            objects = meta['objects']; largest = max(objects,key=lambda o:o['point_count'],default={})
            row.update(candidate_count=len(objects),boundary_count=len(meta.get('boundary_flagged',[]))+len(meta.get('boundary_rejected',[])),largest_points=largest.get('point_count',0),largest_area_m2=largest.get('area_m2',0),largest_bbox_m=json.dumps(largest.get('dimensions',[])),below_min_height_points=meta.get('counts',{}).get('below_min_height_points',''),status='complete')
        except Exception as e:
            row['status'] = f'failed: {e}'
            raise
        finally:
            record()
    for source in sources:
        path = analysis/'filtered'/f'{source}.npz'
        base = out/source; base.mkdir()
        if a.legacy_baseline:
            run(source,path,'legacy_xy',None,None,.008,0,base/'legacy_xy')
        for eps in eps_values:
            run(source,path,'depth_dbscan',None,eps,0.,0,base/f'depth_e{eps:g}')
        for threshold in colors:
            floor_dir = base/f'floor_c{threshold:g}'
            call('tasks.remove_floor','--input',path,'--floor-height',a.floor_height,'--seed-height',a.seed_height,'--color-threshold',threshold,'--out',floor_dir)
            meta = json.loads((floor_dir/'floor_model.json').read_text())
            for eps in eps_values:
                run(source,floor_dir/'foreground.npz','color_dbscan',threshold,eps,0.,meta['removed_floor_points'],base/f'color_c{threshold:g}_e{eps:g}')
    print(f'Comparison: {out / "comparison.csv"}. Counts are object proposals, not recognition accuracy. Inspect clusters and removed-floor maps.')


if __name__ == '__main__':
    main()
