"""Add automatic floor-relative slicing to tasks/scout_workspace.py.
Run from the robot_starter_bimanual root. No robot motion code is changed.
"""
import ast
from pathlib import Path

HELPER = '''def slice_floor_map(floor_path, out, max_height):
    """Keep measured points at or below a vertical height above the fitted floor.

    Full environment and floor maps remain untouched. Synthetic floor points
    stay separate from measured points and are never used to infer free space.
    """
    if not np.isfinite(max_height) or max_height <= 0:
        raise ValueError('Expected positive finite --max-height')
    with np.load(floor_path, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    xyz = data['xyz']
    plane = np.asarray(data['plane'], dtype=float)
    if (plane.shape != (4,) or not np.isfinite(plane).all()
            or not np.isclose(np.linalg.norm(plane[:3]), 1) or plane[2] <= 0):
        raise ValueError('Expected normalized upward fitted floor plane')
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError('Invalid measured cloud')
    h = (xyz @ plane[:3] + plane[3]) / plane[2]
    keep = h <= max_height
    if not keep.any():
        raise ValueError('Height cutoff leaves no measured points')
    sliced = dict(xyz=xyz[keep], height_above_floor=h[keep], plane=plane,
                  map_frame=data['map_frame'], bounds_xy=data['bounds_xy'],
                  max_height_m=max_height)
    if 'rgb' in data:
        if data['rgb'].shape != xyz.shape:
            raise ValueError('RGB and XYZ shape mismatch')
        sliced['rgb'] = data['rgb'][keep]
    np.savez_compressed(out/'environment_sliced.npz', **sliced)
    np.savez_compressed(out/'floor_sliced.npz', **sliced,
                        synthetic_floor_xyz=data['synthetic_floor_xyz'],
                        plane_threshold_m=data['plane_threshold_m'])
    print(f'Floor-relative slice: {keep.sum():,}/{len(xyz):,} measured points retained '
          f'(maximum height {max_height:.3f} m); {(~keep).sum():,} excluded above cutoff', flush=True)
    return out/'floor_sliced.npz'


'''


def patch(s):
    if 'def slice_floor_map(' in s:
        if '--max-height' not in s or 'save_height(sliced_floor,' not in s:
            raise ValueError('Partial patch detected; inspect the file manually')
        return s
    anchor = 'def process(a):'
    old = "    save_height(out/'floor.npz', out/'height.npz', a.resolution)"
    parser = "        s.add_argument('--threshold',"
    for marker in (anchor,old,parser):
        if s.count(marker) != 1:
            raise ValueError(f'Unexpected scout_workspace.py version: {marker!r}')
    s = s.replace(anchor, HELPER + anchor, 1)
    s = s.replace(old, "    sliced_floor = slice_floor_map(out/'floor.npz', out, a.max_height)\n    save_height(sliced_floor, out/'height.npz', a.resolution)", 1)
    s = s.replace(parser, "        s.add_argument('--max-height', type=float, default=.40, help='Maximum vertical height (m) above fitted floor for object search and height map')\n"+parser, 1)
    # Handle older copies missing the parent directory fix.
    s = s.replace('    out.mkdir();', '    out.mkdir(parents=True);', 1)
    ast.parse(s)
    return s


def main():
    p = Path('tasks/scout_workspace.py')
    original = p.read_text()
    updated = patch(original)
    if updated == original:
        print('Floor-relative slicing already enabled.')
        return
    backup = p.with_name(p.name + '.pre_slice.bak')
    with backup.open('x') as f:
        f.write(original)
    p.write_text(updated)
    print('Updated:', p, '| backup:', backup)
    print('Automatic RANSAC then slicing enabled; default --max-height 0.40 m.')
    print('RGB, existing motion code, and unsliced maps preserved.')

if __name__ == '__main__':
    main()
