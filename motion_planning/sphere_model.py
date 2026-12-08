"""Conservative convex-region sphere covers, in metres, generated once per run.

A mesh is enclosed by its convex hull (including its interior). Recursive
plane cuts partition that hull; each child hull is enclosed by a sphere.
This is deliberately conservative for concave shapes and not a fitted surface
point cloud. No robot commands. NumPy/SciPy only.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from .collision_checker import corners

@dataclass
class SphereCover:
    """Local centres (N,3), radii (N,), and enclosing broad-phase sphere."""
    centers: np.ndarray
    radii: np.ndarray
    coarse_center: np.ndarray
    coarse_radius: float

    @classmethod
    def from_vertices(cls, vertices, target_radius=.035, max_depth=7):
        """Cover the entire convex hull of vertices, not just STL vertices.

        Args:
            vertices: Nx3 finite link-local points, metres.
            target_radius: desired maximum radius, metres (best effort).
            max_depth: bound on subdivision depth; larger spheres may remain.
        Returns:
            SphereCover with conservative fine and coarse spheres.
        """
        v=np.unique(np.asarray(vertices,dtype=float),axis=0)
        if v.ndim!=2 or v.shape[1]!=3 or not len(v) or not np.isfinite(v).all():
            raise ValueError('Invalid collision vertices')
        if not np.isfinite(target_radius) or target_radius<=0 or not 0<=max_depth<=12:
            raise ValueError('Invalid sphere resolution')
        centers=[]; radii=[]
        def enclose(p):
            c=(p.min(0)+p.max(0))/2
            return c,float(np.linalg.norm(p-c,axis=1).max()+1e-8)
        def recurse(p,depth):
            c,r=enclose(p)
            if r<=target_radius or depth>=max_depth:
                centers.append(c); radii.append(r); return
            try:
                hull=ConvexHull(p)
            except QhullError:
                # A box encloses any degenerate hull; inflate zero dimensions.
                p=corners(p.min(0)-1e-7,p.max(0)+1e-7)
                hull=ConvexHull(p)
            # Principal direction of hull vertices, not the STL sampling density.
            hv=p[hull.vertices]; _,_,vt=np.linalg.svd(hv-hv.mean(0),full_matrices=False)
            a=vt[0]; x=p@a; mid=(x.min()+x.max())/2
            edges=np.concatenate([hull.simplices[:,[0,1]],hull.simplices[:,[1,2]],hull.simplices[:,[2,0]]]); edges=np.unique(np.sort(edges,axis=1),axis=0)
            i,j=edges.T; hit=(x[i]-mid)*(x[j]-mid)<0; i,j=i[hit],j[hit]
            cut=p[i]+((mid-x[i])/(x[j]-x[i]))[:,None]*(p[j]-p[i])
            if not len(cut):
                centers.append(c); radii.append(r); return
            for side in (x<=mid,x>=mid):
                child=np.unique(np.vstack((p[side],cut)),axis=0)
                if len(child): recurse(child,depth+1)
        try: v=v[ConvexHull(v).vertices]
        except QhullError: v=corners(v.min(0)-1e-7,v.max(0)+1e-7)
        recurse(v,0)
        C=np.asarray(centers); R=np.asarray(radii); c=(C.min(0)+C.max(0))/2
        # Broad-phase sphere must enclose the fine spheres, not merely the mesh.
        return cls(C,R,c,float(np.max(np.linalg.norm(C-c,axis=1)+R)+1e-8))

    def transformed(self,T):
        """Return world centres and broad centre using a rigid 4x4 transform."""
        return self.centers@T[:3,:3].T+T[:3,3],self.coarse_center@T[:3,:3].T+T[:3,3]
