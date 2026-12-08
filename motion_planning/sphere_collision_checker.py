"""HW8-style broad/fine sphere screening of sampled whole-cell configurations."""
import numpy as np
from scipy.spatial import cKDTree
from urllib.parse import urlparse, unquote
from .collision_checker import CollisionChecker, stl_vertices, corners
from .sphere_model import SphereCover

class SphereCollisionChecker(CollisionChecker):
    """Reuse URDF tree, geometry origins, and explicit pair exclusions.

    All distances metres. Convex hull covers may flag empty concavities.
    No continuous collision certification or physical execution permission.
    """
    def __init__(self,urdf,moving_joints,margin=.005,radius=.035,finger_radius=.012,max_depth=7):
        super().__init__(urdf,moving_joints,margin)
        self.covers=[]; cache={}; vertices={}
        links={l.get('name'):l for l in self.root.findall('link')}
        for name,i,T,_ in self.parts:
            g=links[name].findall('collision')[i].find('geometry')[0]
            target=finger_radius if any(s in name for s in ('finger','camera','gripper')) else radius
            if g.tag=='mesh':
                path=unquote(urlparse(g.get('filename')).path); scale=tuple(np.fromstring(g.get('scale','1 1 1'),sep=' ')); key=(path,scale,target,max_depth)
                if key not in cache:
                    if path not in vertices: vertices[path]=stl_vertices(path)
                    cache[key]=SphereCover.from_vertices(vertices[path]*scale,target,max_depth)
            else:
                size=tuple(np.fromstring(g.get('size'),sep=' ')); key=('box',size,target,max_depth)
                if key not in cache:
                    h=np.asarray(size)/2; cache[key]=SphereCover.from_vertices(corners(-h,h),target,max_depth)
            self.covers.append(cache[key])

    def world_spheres(self,state):
        """Return world-frame centres and broad centres in part order."""
        F=self.transforms(state)
        return [cover.transformed(F[name]@T) for (name,_,T,_),cover in zip(self.parts,self.covers)]

    def screen(self,plan,state,base,table_pose,object_points=None):
        """Return stage-wise plane minima, pair flags and pre-grasp cloud flags.

        Fixed jaw widths and other arm; same exclusions as AABB preview.
        Broad phase encloses fine spheres, fine phase checks signed distances.
        Only observed object points checked; unseen object not enclosed.
        """
        W=self.transforms(state)[base]; plane=W@table_pose; n=plane[:3,2]; p=plane[:3,3]
        if not np.isclose(np.linalg.norm(n),1): raise ValueError('Invalid plane normal')
        obj=None
        if object_points is not None:
            pts=np.asarray(object_points)
            if not len(pts) or not np.isfinite(pts).all(): raise ValueError('Invalid object points')
            obj=cKDTree(pts@W[:3,:3].T+W[:3,3])
        warnings={}; objects={}; heights={}
        for t,q,stage in zip(plan.time,plan.q,plan.stage):
            stage=int(stage); poses=self.world_spheres({**state,**dict(zip(self.names,q))})
            for (name,_,_,_),cover,(C,_) in zip(self.parts,self.covers,poses):
                if not self.moving[name]: continue
                h=float(np.min((C-p)@n-cover.radii)); key=(stage,name)
                if key not in heights or h<heights[key][0]: heights[key]=(h,float(t))
                if stage==0 and obj is not None and name not in objects:
                    if np.any(obj.query(C)[0]<=cover.radii+self.margin): objects[name]=float(t)
            for i,j in self.pairs:
                a,b=self.covers[i],self.covers[j]; C,c=poses[i]; D,d=poses[j]
                if np.linalg.norm(c-d)>a.coarse_radius+b.coarse_radius+self.margin: continue
                key=(stage,self.parts[i][0],self.parts[j][0])
                if key in warnings: continue
                r=a.radii[:,None]+b.radii[None,:]+self.margin
                if np.any(np.sum((C[:,None,:]-D[None,:,:])**2,axis=2)<=r*r): warnings[key]=float(t)
        return heights,warnings,objects
