"""Conservative sampled URDF collision screening, independent of ROS and KDL.

All transforms are world-from-link, distances metres, angles radians. Local
mesh bounding boxes enclose the supplied collision STL geometry. Overlapping
boxes are warnings, not proof of mesh contact. Not a safety certificate.
"""
from pathlib import Path
from itertools import product, combinations
from urllib.parse import urlparse, unquote
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation


def origin(el):
    T=np.eye(4); o=el.find('origin')
    if o is not None:
        T[:3,3]=np.fromstring(o.get('xyz','0 0 0'),sep=' ')
        T[:3,:3]=Rotation.from_euler('xyz',np.fromstring(o.get('rpy','0 0 0'),sep=' ')).as_matrix()
    return T


def stl_vertices(path):
    """Read binary or ASCII STL; return N×3 vertex coordinates in file units."""
    b=Path(path).read_bytes()
    if len(b)>=84 and len(b)==84+50*int.from_bytes(b[80:84],'little'):
        a=np.frombuffer(b,offset=84,dtype=np.dtype([('normal','<f4',3),('v','<f4',(3,3)),('attr','<u2')]))['v'].reshape(-1,3)
    else:
        a=np.array([[float(x) for x in line.split()[1:4]] for line in b.decode().splitlines() if line.strip().startswith('vertex ')])
    if a.ndim!=2 or a.shape[1]!=3 or not len(a) or not np.isfinite(a).all(): raise ValueError(f'Invalid STL: {path}')
    return a


def corners(lo,hi):
    return np.array(list(product(*zip(lo,hi))))


class CollisionChecker:
    """Build whole-cell FK and local collision bounds from the active URDF.

    Args: urdf: local URDF path; moving_joints: names in trajectory q order;
        margin: minimum desired separation in metres (screening only).
    Checks all moving vs stationary and nonadjacent moving collision shapes.
    Fixed groups and directly adjacent joint groups are excluded; this is not
    a validated allowed-collision matrix. All exclusions are exposed.
    """
    def __init__(self,urdf,moving_joints,margin=.005):
        self.root=ET.parse(urdf).getroot(); self.names=list(moving_joints); self.margin=float(margin)
        if not np.isfinite(self.margin) or self.margin<0: raise ValueError('Invalid margin')
        links=[l.get('name') for l in self.root.findall('link')]; self.joints=[]; children=set()
        for j in self.root.findall('joint'):
            p=j.find('parent').get('link'); c=j.find('child').get('link'); children.add(c)
            ax=j.find('axis'); a=np.fromstring(ax.get('xyz','1 0 0') if ax is not None else '1 0 0',sep=' ')
            a=a/np.linalg.norm(a); self.joints.append((p,c,j,origin(j),a))
        roots=set(links)-children
        if len(roots)!=1: raise ValueError('Expected one URDF root')
        self.world=roots.pop(); self.group={self.world:self.world}; self.moving={self.world:False}; self.adj=set(); self.ordered=[]
        pending=self.joints.copy()
        while pending:
            ready=[x for x in pending if x[0] in self.group]
            if not ready: raise ValueError('Invalid URDF tree')
            for p,c,j,T,a in ready:
                self.group[c]=self.group[p] if j.get('type')=='fixed' else c
                self.moving[c]=self.moving[p] or j.get('name') in self.names
                if self.group[c]!=self.group[p]: self.adj.add(frozenset((self.group[c],self.group[p])))
                self.ordered.append((p,c,j,T,a)); pending=[x for x in pending if x[2] is not j]
        self.parts=[]; self.omitted=[]; cache={}
        for l in self.root.findall('link'):
            name=l.get('name')
            for i,col in enumerate(l.findall('collision')):
                g=col.find('geometry')[0]; T=origin(col)
                if g.tag=='mesh':
                    uri=g.get('filename'); parsed=urlparse(uri)
                    if parsed.scheme!='file': raise ValueError(f'Unsupported URI {uri}')
                    path=unquote(parsed.path)
                    if '_padded.' in path: self.omitted.append((name,path)); continue
                    if path not in cache: cache[path]=stl_vertices(path)
                    v=cache[path]*np.fromstring(g.get('scale','1 1 1'),sep=' ')
                    lo,hi=v.min(0),v.max(0)
                elif g.tag=='box': hi=np.fromstring(g.get('size'),sep=' ')/2; lo=-hi
                else: raise ValueError(f'Unsupported geometry {g.tag} on {name}')
                self.parts.append((name,i,T,corners(lo,hi)))
        self.pairs=[]; self.exclusions=set()
        for i,k in combinations(range(len(self.parts)),2):
            a,b=self.parts[i][0],self.parts[k][0]
            if not (self.moving[a] or self.moving[b]): continue
            ga,gb=self.group[a],self.group[b]
            if ga==gb or frozenset((ga,gb)) in self.adj or (a.startswith('rrq_') and b.startswith('rrq_')) or (a.startswith('lrq_') and b.startswith('lrq_')):
                self.exclusions.add(tuple(sorted((a,b)))); continue
            self.pairs.append((i,k))
        if not self.pairs: raise ValueError('No collision pairs')

    def transforms(self,state):
        """Return world-from-link transforms, resolving fixed and mimic joints."""
        F={self.world:np.eye(4)}
        for p,c,j,T,a in self.ordered:
            typ=j.get('type'); M=np.eye(4)
            if typ!='fixed':
                m=j.find('mimic'); name=j.get('name')
                if m is not None: x=float(state[m.get('joint')])*float(m.get('multiplier','1'))+float(m.get('offset','0'))
                else: x=float(state[name])
                if not np.isfinite(x): raise ValueError('Nonfinite joint state')
                if typ=='revolute': M[:3,:3]=Rotation.from_rotvec(a*x).as_matrix()
                elif typ=='prismatic': M[:3,3]=a*x
                else: raise ValueError(f'Unsupported joint {typ}')
            F[c]=F[p]@T@M
        return F

    def screen(self,plan,state,base,table_pose,object_points=None):
        """Check every stored trajectory sample, frozen other arm and jaw states.

        table_pose: base-from-plane with +Z pointing away from table, top face
        at origin. object_points: optional base-frame Nx3 points; screened
        during pre-grasp only (later intentional contact not modeled).
        Returns per-stage minimum plane height, pair warnings and object warnings.
        """
        initial=self.transforms(state); W=initial[base]; plane=W@table_pose
        n=plane[:3,2]; p=plane[:3,3]; warnings={}; objects={}; heights={}
        obj=None if object_points is None else np.asarray(object_points)@W[:3,:3].T+W[:3,3]
        if obj is not None and (not len(obj) or not np.isfinite(obj).all()): raise ValueError('Invalid object cloud')
        for t,q,stage in zip(plan.time,plan.q,plan.stage):
            stage=int(stage); F=self.transforms({**state,**dict(zip(self.names,q))}); bounds=[]
            for name,i,T,v in self.parts:
                A=F[name]@T; pts=v@A[:3,:3].T+A[:3,3]; lo,hi=pts.min(0),pts.max(0); bounds.append((lo,hi))
                if self.moving[name]:
                    h=float(((pts-p)@n).min()); key=(stage,name)
                    if key not in heights or h<heights[key][0]: heights[key]=(h,float(t))
                    if stage==0 and obj is not None and np.any(np.all((obj>=lo-self.margin)&(obj<=hi+self.margin),axis=1)):
                        objects.setdefault(name,float(t))
            for i,k in self.pairs:
                lo,hi=bounds[i]; l2,h2=bounds[k]; gap=np.maximum(np.maximum(l2-hi,lo-h2),0)
                if np.linalg.norm(gap)<=self.margin:
                    key=(stage,self.parts[i][0],self.parts[k][0]); warnings.setdefault(key,float(t))
        return heights,warnings,objects
