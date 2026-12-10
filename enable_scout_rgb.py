"""Enable RGB in existing scouting scripts. Run once from the repository root.
Only capture/fusion/processing/visualization code is changed, never robot motion.
"""
from pathlib import Path
import ast


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Expected exactly one matching code block: {old[:100]!r}')
    return text.replace(old, new, 1)


HELPERS = '''def decode_cloud_xyzrgb(msg):
    """Read aligned XYZ and packed RGB, retaining float RGB bit patterns."""
    fields = {f.name: f for f in msg.fields}
    endian = '>' if msg.is_bigendian else '<'
    def read(name, dtype, allowed):
        f = fields[name]
        if f.datatype not in allowed or f.count != 1 or f.offset + 4 > msg.point_step:
            raise ValueError(f'Unsupported PointCloud2 field: {name}')
        return np.ndarray((msg.height, msg.width), dtype=endian+dtype,
                          buffer=msg.data, offset=f.offset,
                          strides=(msg.row_step, msg.point_step)).reshape(-1)
    xyz = np.column_stack([read(k, 'f4', (7,)) for k in ('x','y','z')])
    color_field = next((k for k in ('rgb','rgba') if k in fields), None)
    rgb = None
    if color_field is not None:
        packed = read(color_field, 'u4', (6,7))
        rgb = np.column_stack(((packed >> 16) & 255,
                               (packed >> 8) & 255, packed & 255)).astype(np.uint8)
    keep = np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz, axis=1) > 1e-6)
    return xyz[keep], None if rgb is None else rgb[keep]


def voxelize_rgb(points, colors, size):
    """Same occupied voxel centers as voxelize(), with average RGB per voxel."""
    if colors is None:
        centers, counts = voxelize(points, size)
        return centers, counts, None
    points, colors = np.asarray(points), np.asarray(colors)
    if (points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape
            or not np.isfinite(points).all() or not np.isfinite(colors).all()
            or not np.isfinite(size) or size <= 0):
        raise ValueError('Invalid XYZ/RGB or voxel size')
    ids, inverse, counts = np.unique(np.floor(points / size).astype(np.int64),
                                     axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    sums = np.column_stack([np.bincount(inverse, weights=colors[:, k], minlength=len(ids))
                           for k in range(3)])
    rgb = np.clip(np.rint(sums / counts[:, None]), 0, 255).astype(np.uint8)
    return (ids + .5) * size, counts, rgb


'''


def patch_capture(s):
    s = replace(s, 'def stationary_states(', HELPERS + 'def stationary_states(')
    s = replace(s, "            xyz = point_cloud2.read_points_numpy(msg, field_names=['x','y','z'], skip_nans=True).reshape(-1,3)\n            xyz = xyz[np.isfinite(xyz).all(axis=1)]\n            xyz = xyz[np.linalg.norm(xyz, axis=1) > 1e-6]", '            xyz, rgb = decode_cloud_xyzrgb(msg)')
    s = replace(s, '            if c in matched_states:', '''            if rgb is not None:
                records[c]['rgb'] = rgb
            else:
                print(f'{c}: no packed RGB field; saving XYZ only', flush=True)
            if c in matched_states:''')
    s = replace(s, '    all_points, sources, origins, stamps = [], [], [], []', '    all_points, sources, origins, stamps, all_rgb = [], [], [], [], []')
    s = replace(s, "            if args.bounds is not None:\n                points = points[np.all((points >= low) & (points <= high), axis=1)]\n            all_points.append(points)", """            rgb = data['rgb'] if 'rgb' in data else None
            if args.bounds is not None:
                keep = np.all((points >= low) & (points <= high), axis=1)
                points = points[keep]
                if rgb is not None: rgb = rgb[keep]
            all_points.append(points)
            all_rgb.append(rgb)""")
    s = replace(s, '    centers, counts = voxelize(points, args.voxel)\n    output.parent', '''    if any(c is not None for c in all_rgb) and not all(c is not None for c in all_rgb):
        raise ValueError('Do not mix colored and XYZ-only snapshots')
    colors = np.concatenate(all_rgb) if all(c is not None for c in all_rgb) else None
    centers, counts, rgb = voxelize_rgb(points, colors, args.voxel)
    output.parent''')
    s = replace(s, 'camera_origins=np.asarray(origins), stamp_ns=np.asarray(stamps))', "camera_origins=np.asarray(origins), stamp_ns=np.asarray(stamps),\n                        **({'rgb': rgb} if rgb is not None else {}))")
    s = replace(s, "    with output.with_suffix('.ply').open('w') as f:\n        f.write(f'ply\\nformat ascii 1.0\\nelement vertex {len(centers)}\\nproperty float x\\nproperty float y\\nproperty float z\\nend_header\\n')\n        np.savetxt(f, centers, fmt='%.6f')", """    if rgb is not None:
        from perception.fit_floor import write_ply
        write_ply(output.with_suffix('.ply'), centers, rgb)
    else:
        with output.with_suffix('.ply').open('w') as f:
            f.write(f'ply\\nformat ascii 1.0\\nelement vertex {len(centers)}\\nproperty float x\\nproperty float y\\nproperty float z\\nend_header\\n')
            np.savetxt(f, centers, fmt='%.6f')""")
    return s


def patch_workspace(s):
    s = replace(s, 'from perception.scout_map import transform_points, voxelize', 'from perception.scout_map import transform_points, voxelize, voxelize_rgb')
    s = replace(s, '    raw=[]; clean=[]; removed=[]; sources=[]', '    raw=[]; clean=[]; removed=[]; sources=[]\n    raw_rgb=[]; clean_rgb=[]; removed_rgb=[]')
    s = replace(s, '            points=points[np.all((points>=low)&(points<=high),axis=1)]', '''                rgb=f['rgb'] if 'rgb' in f else None
            keep=np.all((points>=low)&(points<=high),axis=1)
            points=points[keep]
            if rgb is not None: rgb=rgb[keep]''')
    s = replace(s, '            print(f\'{path}: {len(points):,} cropped, {mask.sum():,} near robot (candidate only)\')', '''            raw_rgb.append(rgb)
            clean_rgb.append(None if rgb is None else rgb[~mask])
            removed_rgb.append(None if rgb is None else rgb[mask])
            print(f'{path}: {len(points):,} cropped, {mask.sum():,} near robot (candidate only)')''')
    # Accommodate the user's earlier parent directory fix without changing motion code.
    if '    out.mkdir();' in s: s = replace(s, '    out.mkdir();', '    out.mkdir(parents=True);')
    elif '    out.mkdir()' in s: s = replace(s, '    out.mkdir()', '    out.mkdir(parents=True)')
    s = replace(s, "    for name,arrays in [('raw',raw),('environment',clean),('near_robot',removed)]:\n        points=np.concatenate(arrays); centers,counts=voxelize(points,a.voxel)\n        np.savez_compressed(out/f'{name}.npz',xyz=centers,counts=counts,map_frame='world',source_files=np.asarray(sources),voxel_size_m=a.voxel)", '''    for name,arrays,color_arrays in [('raw',raw,raw_rgb),('environment',clean,clean_rgb),('near_robot',removed,removed_rgb)]:
        points=np.concatenate(arrays)
        if any(c is not None for c in color_arrays) and not all(c is not None for c in color_arrays):
            raise ValueError('Do not mix colored and XYZ-only snapshots')
        colors=np.concatenate(color_arrays) if all(c is not None for c in color_arrays) else None
        centers,counts,rgb=voxelize_rgb(points,colors,a.voxel)
        np.savez_compressed(out/f'{name}.npz',xyz=centers,counts=counts,map_frame='world',source_files=np.asarray(sources),voxel_size_m=a.voxel,**({'rgb':rgb} if rgb is not None else {}))''')
    return s


def patch_floor(s):
    s = replace(s, "        frame=str(f['map_frame'])", "        frame=str(f['map_frame'])\n        rgb=np.asarray(f['rgb'],dtype=np.uint8) if 'rgb' in f else None")
    s = replace(s, '    xyz=xyz[np.isfinite(xyz).all(axis=1)]', '''    keep=np.isfinite(xyz).all(axis=1)
    xyz=xyz[keep]
    if rgb is not None: rgb=rgb[keep]''')
    s = replace(s, '    colors=np.tile([210,210,210],(len(xyz),1))\n    colors[np.abs(signed)<=a.threshold]=[40,140,240]', '''    colors=rgb if rgb is not None else np.tile([210,210,210],(len(xyz),1))
    if rgb is None: colors[np.abs(signed)<=a.threshold]=[40,140,240]''')
    s = replace(s, 'map_frame=frame,plane_threshold_m=a.threshold)', "map_frame=frame,plane_threshold_m=a.threshold,**({'rgb':rgb} if rgb is not None else {}))")
    return s


def patch_publish(s):
    s = replace(s, '            colors = np.tile([210, 210, 210], (len(xyz), 1))', "            colors = np.asarray(data['rgb']).copy() if 'rgb' in data else np.tile([210, 210, 210], (len(xyz), 1))")
    s = replace(s, "                colors[np.abs(xyz @ plane[:3] + plane[3]) <= float(data['plane_threshold_m'])] = [40, 140, 240]", "                if 'rgb' not in data:\n                    colors[np.abs(xyz @ plane[:3] + plane[3]) <= float(data['plane_threshold_m'])] = [40, 140, 240]")
    return s


def main():
    patches = {'perception/scout_map.py':patch_capture,
               'tasks/scout_workspace.py':patch_workspace,
               'perception/fit_floor.py':patch_floor,
               'perception/publish_map.py':patch_publish}
    changes = []
    for name, patch in patches.items():
        path=Path(name); original=path.read_text(); updated=patch(original)
        ast.parse(updated, filename=name)
        backup=path.with_name(path.name+'.pre_rgb.bak')
        if backup.exists(): raise FileExistsError(f'Backup already exists: {backup}')
        changes.append((path,backup,original,updated))
    for path,backup,original,updated in changes:
        backup.write_text(original)
        path.write_text(updated)
        print('Updated', path, '| backup:', backup)
    print('RGB enabled. Old XYZ-only scans remain readable. No robot motion code changed.')

if __name__=='__main__': main()
