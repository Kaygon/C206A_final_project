"""Fit a near-horizontal support plane to a fused scout_map NPZ (diagnostic only).
All coordinates and distances are metres, in the input map frame, assumed Z-up.
No ROS or robot commands. Preserves original observations; synthetic floor is separate.
"""
import argparse
from pathlib import Path
import numpy as np


def fit_plane(xyz, threshold=.008, max_tilt=12., iterations=1000, seed=0):
    xyz = np.asarray(xyz, dtype=float)
    if len(xyz) < 30:
        raise ValueError('Need at least 30 candidate points')
    rng = np.random.default_rng(seed)
    points = xyz[rng.choice(len(xyz), min(16000, len(xyz)), replace=False)]
    best = None
    for _ in range(iterations):
        a,b,c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b-a,c-a)
        length = np.linalg.norm(n)
        if length < 1e-10:
            continue
        n /= length
        if n[2] < 0:
            n = -n
        if n[2] < np.cos(np.deg2rad(max_tilt)):
            continue
        d = -n@a
        hits = np.abs(np.einsum('ij,j->i', points,n)+d) <= threshold
        count = int(hits.sum())
        if best is None or count > best[0]:
            best = count,n,d
    if best is None or best[0] < 30:
        raise RuntimeError('No supported near-horizontal plane found; check ROI and Z axis')
    _,n,d = best
    for _ in range(2):
        inliers = xyz[np.abs(xyz@n+d)<=threshold]
        if len(inliers)<30:
            raise RuntimeError('Insufficient plane support')
        center = inliers.mean(axis=0)
        _,s,vt = np.linalg.svd(inliers-center,full_matrices=False)
        if s[1] < 1e-8:
            raise RuntimeError('Degenerate plane support')
        n = vt[-1]
        if n[2]<0: n=-n
        d = -n@center
    if n[2] < np.cos(np.deg2rad(max_tilt)):
        raise RuntimeError('Refined plane exceeds tilt limit')
    inliers = xyz[np.abs(xyz@n+d)<=threshold]
    if len(inliers)<30: raise RuntimeError('Insufficient final support')
    return n,d,inliers


def floor_grid(n,d,bounds,spacing):
    xmin,xmax,ymin,ymax = bounds
    if not np.isfinite(bounds).all() or xmin>=xmax or ymin>=ymax:
        raise ValueError('Invalid XY bounds')
    nx = int(np.ceil((xmax-xmin)/spacing))+1
    ny = int(np.ceil((ymax-ymin)/spacing))+1
    if nx*ny > 2_000_000:
        raise ValueError('Floor grid too large; crop bounds or increase spacing')
    x,y = np.meshgrid(np.linspace(xmin,xmax,nx),np.linspace(ymin,ymax,ny))
    z = -(n[0]*x+n[1]*y+d)/n[2]
    return np.column_stack((x.ravel(),y.ravel(),z.ravel()))


def write_ply(path, points, colors):
    with path.open('x') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        np.savetxt(f,np.column_stack((points,colors)),fmt='%.6f %.6f %.6f %d %d %d')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',default='scouting/scene_map.npz')
    p.add_argument('--out',default='scouting/floor_map')
    p.add_argument('--z-range',nargs=2,type=float,help='Restrict RANSAC candidates to floor height band')
    p.add_argument('--bounds',nargs=4,type=float,help='xmin xmax ymin ymax of actual support surface; also restricts fit')
    p.add_argument('--threshold',type=float,default=.008)
    p.add_argument('--spacing',type=float,default=.01)
    p.add_argument('--max-tilt',type=float,default=12.)
    p.add_argument('--iterations',type=int,default=1000)
    a=p.parse_args()
    if not np.isfinite([a.threshold,a.spacing,a.max_tilt]).all() or min(a.threshold,a.spacing)<=0 or not 0<a.max_tilt<90 or a.iterations<1:
        p.error('Invalid fit settings')
    out=Path(a.out)
    paths=[out.with_suffix('.npz'),out.with_suffix('.ply'),out.with_name(out.name+'_plane').with_suffix('.ply')]
    if any(x.exists() for x in paths): raise FileExistsError('Choose a new --out prefix')
    with np.load(a.input,allow_pickle=False) as f:
        xyz=np.asarray(f['xyz'],dtype=float)
        frame=str(f['map_frame'])
        rgb=np.asarray(f['rgb'],dtype=np.uint8) if 'rgb' in f else None
    if xyz.ndim!=2 or xyz.shape[1]!=3: raise ValueError('Expected Nx3 xyz')
    keep=np.isfinite(xyz).all(axis=1)
    xyz=xyz[keep]
    if rgb is not None: rgb=rgb[keep]
    candidates=xyz
    if a.bounds:
        xmin,xmax,ymin,ymax=a.bounds
        if not np.isfinite(a.bounds).all() or xmin>=xmax or ymin>=ymax: p.error('Invalid bounds')
        candidates=candidates[(candidates[:,0]>=xmin)&(candidates[:,0]<=xmax)&(candidates[:,1]>=ymin)&(candidates[:,1]<=ymax)]
    if a.z_range:
        lo,hi=a.z_range
        if not np.isfinite([lo,hi]).all() or lo>=hi: p.error('Invalid z range')
        candidates=candidates[(candidates[:,2]>=lo)&(candidates[:,2]<=hi)]
    n,d,inliers=fit_plane(candidates,a.threshold,a.max_tilt,a.iterations)
    bounds=a.bounds or [inliers[:,0].min(),inliers[:,0].max(),inliers[:,1].min(),inliers[:,1].max()]
    grid=floor_grid(n,d,bounds,a.spacing)
    signed=xyz@n+d
    colors=rgb if rgb is not None else np.tile([210,210,210],(len(xyz),1))
    if rgb is None: colors[np.abs(signed)<=a.threshold]=[40,140,240]
    gridcolors=np.tile([45,185,85],(len(grid),1))
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(paths[0],xyz=xyz,synthetic_floor_xyz=grid,plane=np.r_[n,d],bounds_xy=np.asarray(bounds),map_frame=frame,plane_threshold_m=a.threshold,**({'rgb':rgb} if rgb is not None else {}))
    write_ply(paths[1],np.vstack((xyz,grid)),np.vstack((colors,gridcolors)))
    write_ply(paths[2],grid,gridcolors)
    print('Map frame:',frame,'Plane [a,b,c,d]:',np.r_[n,d])
    print(f'Floor fit: {len(inliers):,}/{len(candidates):,} candidate points; RMS {1000*np.sqrt(np.mean((inliers@n+d)**2)):.2f} mm')
    print('XY floor bounds:',bounds,'Height at bounds center:',-(n[0]*(bounds[0]+bounds[1])/2+n[1]*(bounds[2]+bounds[3])/2+d)/n[2])
    print('Saved:',', '.join(map(str,paths)))
    print('Review plane and footprint: largest near-horizontal plane may not be the support surface. Synthetic points are not observations or free-space evidence. Robot returns not removed.')

if __name__=='__main__': main()
