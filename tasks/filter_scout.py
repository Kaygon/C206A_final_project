"""Offline density and multi-view filtering of an existing sliced scouting map.
No ROS nodes, robot motion, or changes to existing source files.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree


def density_mask(xyz, radius, min_neighbors):
    # Count other occupied voxels, not the query voxel itself.
    n = cKDTree(xyz).query_ball_point(xyz, radius, return_length=True, workers=-1) - 1
    return n >= min_neighbors, n


def add_support(query, cloud, radius, support):
    if len(cloud):
        distance, _ = cKDTree(cloud).query(query, k=1, distance_upper_bound=radius, workers=-1)
        support += np.isfinite(distance)


def observed_cloud(path, checker, tolerance):
    from tasks.scout_workspace import robot_candidates
    from perception.scout_map import transform_points
    with np.load(path, allow_pickle=False) as f:
        if str(f['map_frame']) != 'world':
            raise ValueError(f'{path}: expected world frame')
        xyz = transform_points(f['xyz'], f['T_map_camera'])
        state = dict(zip(f['state_names'].tolist(), f['state_values'].tolist()))
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    return xyz[~robot_candidates(xyz, checker, state, tolerance)]


def view_support(query, views, urdf, tolerance, radius, arm_a_only=False):
    from motion_planning.collision_checker import CollisionChecker
    names = [f'sb_shoulder45_bimanual_{arm}_joint{i}'
             for arm in ('arm_a', 'arm_b') for i in range(6)]
    checker = CollisionChecker(urdf, names)
    if checker.world != 'world':
        raise ValueError('Expected world-root URDF')
    support = np.zeros(len(query), dtype=np.int32)
    a_support = np.zeros(len(query), dtype=bool)
    for view in views:
        if arm_a_only:
            add_support(query, observed_cloud(view/'arm_a_wrist_camera.npz', checker, tolerance), radius, support)
            print(f'{view}: support evaluated', flush=True)
            continue
        # Arm B moves between stops; Arm A is stationary and votes at most once.
        cloud_a = observed_cloud(view/'arm_a_wrist_camera.npz', checker, tolerance)
        cloud_b = observed_cloud(view/'arm_b_wrist_camera.npz', checker, tolerance)
        vote = np.zeros(len(query), dtype=np.int32)
        add_support(query, cloud_a, radius, vote)
        a_support |= vote.astype(bool)
        add_support(query, cloud_b, radius, support)
        print(f'{view}: support evaluated', flush=True)
    support += a_support
    return support


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, type=Path, help='processed/floor_sliced.npz')
    p.add_argument('--out', required=True, type=Path, help='New output directory')
    p.add_argument('--views', nargs='+', type=Path, help='Original view_* directories (optional consensus)')
    p.add_argument('--urdf', default='urdf/cell_robotiq.urdf')
    p.add_argument('--robot-tolerance', type=float, default=.05, help='Use same tolerance as input map')
    p.add_argument('--radius', type=float, default=.02)
    p.add_argument('--min-neighbors', type=int, default=5)
    p.add_argument('--match-radius', type=float, default=.015)
    p.add_argument('--min-views', type=int, default=2)
    p.add_argument('--arm-a-only', action='store_true', help='Arm A moves; count each Arm A snapshot once')
    p.add_argument('--resolution', type=float, default=.01)
    a = p.parse_args()
    if not all(np.isfinite(x) and x > 0 for x in (a.radius,a.match_radius,a.resolution)) or not np.isfinite(a.robot_tolerance) or a.robot_tolerance<0 or a.min_neighbors<0 or a.min_views<1:
        p.error('Invalid filter parameters')
    if a.out.exists():
        raise FileExistsError(f'Output already exists: {a.out}')
    if a.views and (len(set(v.resolve() for v in a.views)) != len(a.views) or a.min_views>len(a.views)+(0 if a.arm_a_only else 1)):
        p.error('Use distinct view directories and feasible --min-views')
    with np.load(a.input, allow_pickle=False) as f:
        data = {k:f[k] for k in f.files}
    xyz = np.asarray(data['xyz'], float)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError('Expected finite nonempty measured XYZ')
    if str(data['map_frame'])!='world' or 'plane' not in data or 'bounds_xy' not in data:
        raise ValueError('Expected world-frame floor_sliced.npz')
    if 'rgb' in data and data['rgb'].shape!=xyz.shape:
        raise ValueError('RGB shape mismatch')
    from tasks.scout_workspace import save_height
    keep, neighbors = density_mask(xyz,a.radius,a.min_neighbors)
    if not keep.any(): raise ValueError('Density filter removed everything; reduce --min-neighbors')
    support = None
    if a.views:
        support = view_support(xyz, a.views, a.urdf, a.robot_tolerance, a.match_radius, a.arm_a_only)
    a.out.mkdir(parents=True)
    def save(name, mask, height=False):
        # Keep synthetic floor separate; never count it in density or view votes.
        d = {k:data[k] for k in ('map_frame','plane','bounds_xy','plane_threshold_m','max_height_m') if k in data}
        d.update(xyz=xyz[mask], neighbors=neighbors[mask])
        if 'rgb' in data: d['rgb']=data['rgb'][mask]
        if support is not None: d['view_support']=support[mask]
        np.savez_compressed(a.out/f'{name}.npz', **d)
        if height and mask.any():
            if 'synthetic_floor_xyz' in data:
                np.savez_compressed(a.out/f'{name}_floor.npz', **d, synthetic_floor_xyz=data['synthetic_floor_xyz'])
            save_height(a.out/f'{name}.npz', a.out/f'{name}_height.npz', a.resolution)
        print(f'{name}: {mask.sum():,}/{len(xyz):,} points', flush=True)
    save('density',keep,True)
    save('isolated',~keep)
    if support is not None:
        save('consensus',keep & (support>=a.min_views),True)
        save('uncertain',keep & (support<a.min_views))
    print('Filtered maps are for object discovery only; retain original observations for obstacles. No motion.')

if __name__=='__main__':
    main()
