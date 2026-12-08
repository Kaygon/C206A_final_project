"""Load remaining stages from a reviewed frozen grasp; no ROS or motion.

Units: seconds, radians, metres. Reconstruct sampled joint trajectories with
clamped cubics, validate derivative extrema and sampled FK against the export.
The reconstruction is not necessarily the exact original Cartesian spline.
"""
from pathlib import Path
import hashlib, io
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp
from .robot_kinematics import RobotKinematics
from .motion_limits import MotionLimits

class RemainingPlan:
    def __init__(self,path,urdf,limits=None):
        limits = limits if limits is not None else MotionLimits()
        raw=Path(path).read_bytes(); self.digest=hashlib.sha256(raw).hexdigest()
        self.model=RobotKinematics(urdf,'arm_b_base','arm_b_tcp')
        with np.load(io.BytesIO(raw),allow_pickle=False) as f:
            if str(f['urdf_sha256'])!=hashlib.sha256(Path(urdf).read_bytes()).hexdigest(): raise ValueError('URDF mismatch')
            if str(f['base'])!='arm_b_base' or str(f['tip'])!='arm_b_tcp' or list(f['joint_names'])!=list(self.model.names): raise ValueError('Model mismatch')
            limits.check_export(f); limits.check_urdf(urdf, self.model.names)
            t,q,stage,tcp=[f[k].copy() for k in ('time','q','stage','tcp')]
            self.created=float(f['created_unix']); self.state=dict(zip(f['state_names'].tolist(),f['state_values'].tolist()))
        if t.ndim!=1 or q.shape!=(len(t),6) or stage.shape!=t.shape or tcp.shape!=(len(t),4,4) or not all(np.isfinite(a).all() for a in (t,q,tcp)) or not np.isfinite(self.created) or t[0]!=0 or np.any(np.diff(t)<=0): raise ValueError('Invalid samples')
        if not all(np.isfinite(v) for v in self.state.values()) or np.any(q<self.model.lower) or np.any(q>self.model.upper): raise ValueError('Invalid state/limits')
        if not np.array_equal(np.unique(stage),[0,1,2]) or np.any(np.diff(stage)<0): raise ValueError('Invalid stage sequence')
        self.segments={}
        for i in (1,2):
            ids=np.flatnonzero(stage==i); ids=np.r_[ids[0]-1,ids]
            x=(t[ids]-t[ids[0]])/limits.speed_scale; y=q[ids]; duration=float(x[-1])
            if len(x)<3 or duration<=0 or duration>120 or np.max(np.abs(y-y[0]))>np.deg2rad(30): raise ValueError('Unexpected remaining motion extent')
            s=CubicSpline(x,y,bc_type='clamped'); c=s.c; h=np.diff(x)[:,None]
            with np.errstate(divide='ignore',invalid='ignore'): roots=-c[1]/(3*c[0])
            roots=np.where((roots>0)&(roots<h)&np.isfinite(roots),roots,0.)
            v=lambda a: 3*c[0]*a*a+2*c[1]*a+c[2]
            vmax=max(np.max(np.abs(v(a))) for a in (0,h,roots)); amax=max(np.max(np.abs(6*c[0]*a+2*c[1])) for a in (0,h))
            if vmax>limits.execution_velocity+1e-4 or amax>limits.execution_acceleration+1e-4: raise ValueError(f'Stage {i} reconstructed derivative limits exceeded: {vmax:.5f}, {amax:.5f}')
            # Exact coordinate extrema from derivative roots, including endpoints.
            for j in range(6):
                for k in range(len(h)):
                    for root in np.roots([3*c[0,k,j],2*c[1,k,j],c[2,k,j]]):
                        if abs(root.imag)<1e-10 and 0<root.real<h[k,0]:
                            val=np.polyval(c[:,k,j],root.real)
                            if val<self.model.lower[j] or val>self.model.upper[j]: raise ValueError('Spline joint limit exceeded')
            # Check against exported TCP and intended segment interpolation.
            ts=np.linspace(0,duration,max(201,len(x)*4,int(np.ceil(duration*200))+1)); qs=s(ts)
            actual=np.asarray([self.model.fk(z) for z in qs]); pos=np.column_stack([np.interp(ts,x,tcp[ids,k,3]) for k in range(3)])
            rot=Slerp(x,Rotation.from_matrix(tcp[ids,:3,:3]))(ts)
            pe=np.max(np.linalg.norm(actual[:,:3,3]-pos,axis=1)); re=np.max((rot*Rotation.from_matrix(actual[:,:3,:3]).inv()).magnitude())
            if pe>.0002 or re>np.deg2rad(.05): raise ValueError(f'Stage {i} differs from exported path: {pe*1000:.3f} mm, {np.degrees(re):.3f} deg')
            self.segments[i]=(s,duration)
        if not np.allclose(self.segments[1][0](self.segments[1][1]),self.segments[2][0](0),atol=1e-9): raise ValueError('Stage discontinuity')
    def curve(self,stage,t):
        s,d=self.segments[stage]; return s(np.clip(t,0,d))
    def duration(self,stage): return self.segments[stage][1]
