"""Offline 3D DBSCAN or height-map object proposals and optional read-only RViz visualization.
Run from repository root: python -m tasks.cluster_objects cluster --input ... --out ...
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

PALETTE = np.array([[50,145,245],[235,155,45],[35,190,125],[190,95,220],
                    [240,90,100],[35,190,205],[170,180,50],[110,110,235]], dtype=np.uint8)


def cluster(data, margin=.20, xy=None, resolution=.01, min_height=.008,
            max_height=.40, min_area=.001, gap_cells=1):
    xyz = np.asarray(data['xyz'], float)
    plane = np.asarray(data['plane'], float)
    bounds = np.asarray(data['bounds_xy'], float).reshape(4)
    if str(data['map_frame']) != 'world':
        raise ValueError('Expected world-frame map')
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError('Invalid XYZ')
    if plane.shape != (4,) or not np.isfinite(plane).all() or plane[2] <= .9 or not np.isclose(np.linalg.norm(plane[:3]),1,atol=1e-4):
        raise ValueError('Expected normalized near-horizontal upward plane')
    if not np.isfinite(bounds).all() or not (bounds[0]<bounds[1] and bounds[2]<bounds[3]):
        raise ValueError('Invalid bounds_xy')
    if not all(np.isfinite(v) for v in (margin,resolution,min_height,max_height,min_area)) or margin<0 or resolution<=0 or min_height<0 or max_height<=min_height or min_area<=0 or not 0<=gap_cells<=5:
        raise ValueError('Invalid clustering parameters')
    roi = np.asarray(xy if xy is not None else bounds + [margin,-margin,margin,-margin], float)
    if not np.isfinite(roi).all() or not (bounds[0]<=roi[0]<roi[1]<=bounds[1] and bounds[2]<=roi[2]<roi[3]<=bounds[3]):
        raise ValueError('Search bounds must lie inside map bounds')
    nx,ny = np.ceil((bounds[[1,3]]-bounds[[0,2]])/resolution).astype(int)
    if nx*ny>5_000_000: raise ValueError('Grid too large; increase resolution')
    h = (xyz@plane[:3]+plane[3])/plane[2]
    # The source contains measured points only; never incorporate synthetic floor.
    inside = (xyz[:,0]>=bounds[0]) & (xyz[:,0]<bounds[1]) & (xyz[:,1]>=bounds[2]) & (xyz[:,1]<bounds[3])
    keep = inside & (h>=min_height) & (h<=max_height)
    pts = xyz[keep]; heights = h[keep]
    cell = np.floor((pts[:,:2]-bounds[[0,2]])/resolution).astype(int)
    ix,iy = cell.T
    H = np.full((ny,nx), -np.inf)
    np.maximum.at(H,(iy,ix),heights)
    measured = np.isfinite(H)
    H[~measured] = np.nan
    occupied = measured.copy()
    if gap_cells:
        # Closing bridges small gaps, but synthetic bridge cells do not count toward area.
        padded = np.pad(occupied,gap_cells+1)
        closed = ndimage.binary_closing(padded, structure=np.ones((3,3),bool), iterations=gap_cells)
        g=gap_cells+1
        occupied |= closed[g:-g,g:-g]
    labels,n = ndimage.label(occupied, structure=np.ones((3,3),int))
    point_labels = labels[iy,ix]
    # Find full components before applying ROI, so boundary-crossing objects are rejected, not truncated.
    result=[]; rejected=[]; final=np.zeros_like(labels)
    rgb = data.get('rgb')
    if rgb is not None:
        rgb=np.asarray(rgb)
        if rgb.shape!=xyz.shape or not np.isfinite(rgb).all(): raise ValueError('Invalid RGB')
        rgb=np.clip(rgb[keep],0,255).astype(np.uint8)
    for lid,sl in enumerate(ndimage.find_objects(labels),1):
        if sl is None: continue
        sub=labels[sl]==lid
        area=float(np.count_nonzero(sub & measured[sl])*resolution**2)
        if area<min_area: continue
        sel=point_labels==lid
        p=pts[sel]; hh=heights[sel]
        lo=p.min(0); hi=p.max(0)
        # Reject components near or crossing boundary, including their grid footprint.
        if lo[0]<roi[0]+resolution or hi[0]>roi[1]-resolution or lo[1]<roi[2]+resolution or hi[1]>roi[3]-resolution:
            rejected.append({'component':lid,'reason':'boundary','min':lo.tolist(),'max':hi.tolist(),'area_m2':area})
            continue
        cid=len(result)+1
        final[sl][sub]=cid
        # XY centroid based on unique observed cells, not sampling density.
        cells=np.unique(cell[sel],axis=0)
        xy_center=(bounds[[0,2]]+(cells+.5)*resolution).mean(0)
        info={'id':cid,'centroid_xy':xy_center.tolist(),'centroid_xyz':p.mean(0).tolist(),
              'bbox_min':lo.tolist(),'bbox_max':hi.tolist(),'dimensions':(hi-lo).tolist(),
              'max_height_m':float(hh.max()),'area_m2':area,'point_count':len(p),
              'color':PALETTE[(cid-1)%len(PALETTE)].tolist()}
        result.append((info,p,hh,None if rgb is None else rgb[sel]))
    return result,rejected,final,H,roi,bounds,plane


def dbscan_labels(points, eps, min_samples):
    """Exact Euclidean DBSCAN using SciPy; min_samples includes the point itself.

    Expand only core points. Border points do not connect core components.
    Neighborhoods are fetched on demand rather than materializing an N x N matrix.
    """
    if not len(points):
        return np.empty(0, dtype=np.int32)
    tree = cKDTree(points)
    core = tree.query_ball_point(points, eps, return_length=True, workers=-1) >= min_samples
    labels = np.full(len(points), -1, dtype=np.int32)
    cid = 0
    for seed in np.flatnonzero(core):
        if labels[seed] >= 0:
            continue
        labels[seed] = cid
        queue = [int(seed)]
        while queue:
            i = queue.pop()
            neighbors = np.asarray(tree.query_ball_point(points[i], eps), dtype=np.intp)
            new = neighbors[labels[neighbors] == -1]
            labels[new] = cid
            queue.extend(new[core[new]].tolist())
        cid += 1
    return labels


def cluster_dbscan(data, margin=.20, xy=None, resolution=.01, min_height=.015,
                   max_height=.40, min_area=.001, eps=.020, min_samples=5,
                   min_points=50):
    xyz = np.asarray(data['xyz'], float)
    plane = np.asarray(data['plane'], float)
    bounds = np.asarray(data['bounds_xy'], float).reshape(4)
    if str(data['map_frame']) != 'world' or xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError('Expected finite world-frame XYZ')
    if plane.shape != (4,) or not np.isfinite(plane).all() or plane[2] <= .9 or not np.isclose(np.linalg.norm(plane[:3]), 1, atol=1e-4):
        raise ValueError('Expected normalized near-horizontal upward plane')
    if not np.isfinite(bounds).all() or not (bounds[0] < bounds[1] and bounds[2] < bounds[3]):
        raise ValueError('Invalid bounds_xy')
    if not all(np.isfinite(v) for v in (margin,resolution,min_height,max_height,min_area,eps)) or margin < 0 or min(resolution,min_area,eps) <= 0 or not 0 <= min_height < max_height or min_samples < 1 or min_points < 1:
        raise ValueError('Invalid DBSCAN parameters')
    roi = np.asarray(xy if xy is not None else bounds + [margin,-margin,margin,-margin], float)
    if not np.isfinite(roi).all() or not (bounds[0]<=roi[0]<roi[1]<=bounds[1] and bounds[2]<=roi[2]<roi[3]<=bounds[3]):
        raise ValueError('Search bounds must lie inside map bounds')
    nx,ny = np.ceil((bounds[[1,3]]-bounds[[0,2]])/resolution).astype(int)
    if nx*ny > 5_000_000:
        raise ValueError('Grid too large; increase resolution')
    h = (xyz @ plane[:3] + plane[3]) / plane[2]
    inside = (xyz[:,0]>=roi[0]) & (xyz[:,0]<roi[1]) & (xyz[:,1]>=roi[2]) & (xyz[:,1]<roi[3])
    keep = inside & (h>=min_height) & (h<=max_height)
    pts, heights = xyz[keep], h[keep]
    rgb = data.get('rgb')
    if rgb is not None:
        rgb = np.asarray(rgb)
        if rgb.shape != xyz.shape or not np.isfinite(rgb).all():
            raise ValueError('Invalid RGB')
        rgb = np.clip(rgb[keep],0,255).astype(np.uint8)
    cell = np.floor((pts[:,:2]-bounds[[0,2]])/resolution).astype(int)
    ix,iy = cell.T
    H = np.full((ny,nx), -np.inf)
    np.maximum.at(H,(iy,ix),heights)
    H[~np.isfinite(H)] = np.nan
    raw_labels = dbscan_labels(pts, eps, min_samples)
    point_ids = np.zeros(len(pts), dtype=np.int32)
    result, rejected = [], []
    # Group once, rather than scan every point for each component.
    order = np.argsort(raw_labels, kind='stable')
    split = np.flatnonzero(np.diff(raw_labels[order]))+1
    for sel in np.split(order, split):
        if not len(sel) or raw_labels[sel[0]] < 0:
            continue
        lid = int(raw_labels[sel[0]])
        p, hh = pts[sel], heights[sel]
        cells = np.unique(cell[sel], axis=0)
        area = float(len(cells)*resolution**2)
        lo,hi = p.min(0),p.max(0)
        boundary = bool(lo[0]<roi[0]+resolution or hi[0]>roi[1]-resolution or lo[1]<roi[2]+resolution or hi[1]>roi[3]-resolution)
        if len(p)<min_points or area<min_area:
            rejected.append(dict(component=lid, reason='small_cluster', point_count=len(p), area_m2=area, min=lo.tolist(), max=hi.tolist()))
            continue
        cid = len(result)+1
        point_ids[sel] = cid
        info = dict(id=cid, centroid_xy=(bounds[[0,2]]+(cells+.5)*resolution).mean(0).tolist(),
                    centroid_xyz=p.mean(0).tolist(), bbox_min=lo.tolist(), bbox_max=hi.tolist(),
                    dimensions=(hi-lo).tolist(), max_height_m=float(hh.max()), area_m2=area,
                    point_count=len(p), color=PALETTE[(cid-1)%len(PALETTE)].tolist(),
                    boundary_touching=boundary, within_search_margin=not boundary,
                    requires_review=True)
        result.append((info,p,hh,None if rgb is None else rgb[sel]))
    # A 2D grid cannot encode overlapping 3D clusters. Display only the topmost
    # accepted point per cell; exact memberships are in point_labels.npz.
    grid = np.zeros((ny,nx),dtype=np.int32)
    accepted = np.flatnonzero(point_ids>0)
    if len(accepted):
        order = accepted[np.argsort(-heights[accepted],kind='stable')]
        _,first = np.unique(iy[order]*nx+ix[order],return_index=True)
        top = order[first]
        grid[iy[top],ix[top]] = point_ids[top]
    diagnostic = dict(xyz=pts,height_above_floor=heights,dbscan_label=raw_labels,object_id=point_ids,
                      map_frame='world',plane=plane,bounds_xy=bounds,search_bounds_xy=roi)
    if rgb is not None: diagnostic['rgb']=rgb
    counts = dict(input_points=len(xyz),inside_roi=int(inside.sum()),above_height_points=len(pts),
                  dbscan_noise_points=int((raw_labels<0).sum()),small_cluster_points=int(((raw_labels>=0)&(point_ids==0)).sum()),
                  accepted_points=int((point_ids>0).sum()))
    return result,rejected,grid,H,roi,bounds,plane,diagnostic,counts


def run_cluster(a):
    with np.load(a.input,allow_pickle=False) as f:
        data={k:f[k] for k in f.files}
    diagnostic = None
    counts = {}
    if a.method == 'dbscan':
        objects,rejected,labels,H,roi,bounds,plane,diagnostic,counts = cluster_dbscan(
            data,a.margin,a.xy,a.resolution,a.min_height,a.max_height,a.min_area,a.eps,a.min_samples,a.min_points)
    else:
        objects,rejected,labels,H,roi,bounds,plane=cluster(data,a.margin,a.xy,a.resolution,a.min_height,a.max_height,a.min_area,a.gap_cells)
    a.out.mkdir(parents=True,exist_ok=False)
    meta={'map_frame':'world','input':str(a.input),'search_bounds_xy':roi.tolist(),
          'map_bounds_xy':bounds.tolist(),'plane':plane.tolist(),'resolution_m':a.resolution,
          'min_height_m':a.min_height,'max_height_m':a.max_height,'min_area_m2':a.min_area,
          'objects':[o[0] for o in objects], 'method':a.method,
          'boundary_rejected':rejected if a.method=='xy' else [],
          'boundary_flagged':[o[0]['id'] for o in objects if o[0].get('boundary_touching')],
          'small_clusters_rejected':rejected if a.method=='dbscan' else []}
    if diagnostic is not None:
        meta.update(eps_m=a.eps,min_samples=a.min_samples,min_points=a.min_points,counts=counts,
                    labels_note='XY grid shows topmost accepted point; exact 3D IDs in point_labels.npz')
        np.savez_compressed(a.out/'point_labels.npz',**diagnostic)
        mask=diagnostic['object_id']==0
        noise={k:(v[mask] if k in ('xyz','rgb','height_above_floor','dbscan_label','object_id') else v) for k,v in diagnostic.items()}
        np.savez_compressed(a.out/'noise.npz',**noise)
    (a.out/'objects.json').write_text(json.dumps(meta,indent=2)+'\n')
    np.savez_compressed(a.out/'labels.npz',labels=labels,height=H,map_frame='world',plane=plane,bounds_xy=bounds,search_bounds_xy=roi,resolution=a.resolution)
    clouds=[]; colors=[]; ids=[]; originals=[]
    for info,p,h,rgb in objects:
        d=dict(xyz=p,height_above_floor=h,map_frame='world',plane=plane,object_id=info['id'])
        if rgb is not None: d['rgb']=rgb; originals.append(rgb)
        np.savez_compressed(a.out/f"object_{info['id']:02d}.npz",**d)
        clouds.append(p); colors.append(np.tile(info['color'],(len(p),1))); ids.append(np.full(len(p),info['id']))
        print(f"Object {info['id']}: XY {np.round(info['centroid_xy'],3)}, height {info['max_height_m']:.3f} m, {len(p)} points")
    if clouds:
        d=dict(xyz=np.vstack(clouds),rgb=np.vstack(colors),object_id=np.concatenate(ids),map_frame='world',plane=plane)
        np.savez_compressed(a.out/'clusters.npz',**d)
        if originals:
            d['rgb']=np.vstack(originals)
            np.savez_compressed(a.out/'objects_rgb.npz',**d)
    print(f'{len(objects)} candidates, {len(meta["boundary_flagged"])} boundary flagged, {len(rejected)} rejected. Output: {a.out}')
    if counts: print(json.dumps(counts,indent=2))
    print('Object search only. No robot commands or collision certification.')


def publish(a):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
    from geometry_msgs.msg import Point
    from visualization_msgs.msg import Marker, MarkerArray
    meta=json.loads((a.session/'objects.json').read_text())
    if meta['map_frame']!='world': raise ValueError('Expected world frame')
    rclpy.init(); node=Node('scouting_object_markers')
    pub=node.create_publisher(MarkerArray,a.topic,QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,reliability=ReliabilityPolicy.RELIABLE))
    def marker(i,typ,ns,color):
        m=Marker(); m.header.frame_id='world'; m.ns=ns; m.id=i; m.type=typ; m.action=Marker.ADD
        m.pose.orientation.w=1.; m.color.r,m.color.g,m.color.b,m.color.a=map(float,color); return m
    def pt(p): return Point(x=float(p[0]),y=float(p[1]),z=float(p[2]))
    def boxlines(lo,hi):
        v=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
        return [pt(v[k]) for i in range(8) for j in range(i+1,8) if (i^j) in (1,2,4) for k in (i,j)]
    def tick():
        arr=MarkerArray(); clear=Marker(); clear.action=Marker.DELETEALL; clear.header.frame_id='world'; arr.markers.append(clear)
        x0,x1,y0,y1=meta['search_bounds_xy']; A,B,C,D=meta['plane']
        region=marker(0,Marker.LINE_STRIP,'search_region',(0.1,1.,0.3,1.)); region.scale.x=.006
        region.points=[pt((x,y,-(A*x+B*y+D)/C+.005)) for x,y in [(x0,y0),(x1,y0),(x1,y1),(x0,y1),(x0,y0)]]
        arr.markers.append(region)
        for o in meta['objects']:
            i=o['id']; color=[v/255 for v in o['color']]+[1.]
            if o.get('boundary_touching'): color=[1.,.25,.1,1.]
            lo=np.array(o['bbox_min']); hi=np.maximum(np.array(o['bbox_max']),lo+.002)
            m=marker(i,Marker.LINE_LIST,'object_boxes',color); m.scale.x=.004; m.points=boxlines(lo,hi); arr.markers.append(m)
            m=marker(i,Marker.SPHERE,'object_centroids',color); m.pose.position=pt(o['centroid_xyz']); m.scale.x=m.scale.y=m.scale.z=.018; arr.markers.append(m)
            m=marker(i,Marker.TEXT_VIEW_FACING,'object_ids',(1.,1.,1.,1.)); m.pose.position=pt([*o['centroid_xy'],hi[2]+.04]); m.scale.z=.035; m.text=f"Object {i} | {o['max_height_m']*100:.1f} cm" + (' | BOUNDARY' if o.get('boundary_touching') else ''); arr.markers.append(m)
        stamp=node.get_clock().now().to_msg()
        for m in arr.markers: m.header.stamp=stamp
        pub.publish(arr)
    timer=node.create_timer(1.,tick); tick()
    print(f'Publishing {a.topic}. No motion commands.')
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


def main():
    p=argparse.ArgumentParser(description=__doc__); sp=p.add_subparsers(required=True)
    c=sp.add_parser('cluster'); c.add_argument('--input',required=True,type=Path); c.add_argument('--out',required=True,type=Path)
    c.add_argument('--margin',type=float,default=.20); c.add_argument('--xy',type=float,nargs=4,metavar=('XMIN','XMAX','YMIN','YMAX'))
    c.add_argument('--resolution',type=float,default=.01); c.add_argument('--min-height',type=float,default=.015); c.add_argument('--max-height',type=float,default=.40)
    c.add_argument('--min-area',type=float,default=.001); c.add_argument('--gap-cells',type=int,default=1); c.add_argument('--method',choices=['dbscan','xy'],default='dbscan'); c.add_argument('--eps',type=float,default=.020); c.add_argument('--min-samples',type=int,default=5); c.add_argument('--min-points',type=int,default=50); c.set_defaults(func=run_cluster)
    v=sp.add_parser('publish'); v.add_argument('--session',required=True,type=Path); v.add_argument('--topic',default='/scouting/object_markers'); v.set_defaults(func=publish)
    a=p.parse_args(); a.func(a)
if __name__=='__main__': main()
