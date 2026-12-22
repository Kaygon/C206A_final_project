"""Reusable, diagnostic-only joint and Cartesian trajectory generation."""
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp
from .robot_kinematics import errors

@dataclass
class Trajectory:
    """Sampled trajectory: time (s), joint angles (rad), TCP poses (m), stage labels."""
    time: np.ndarray
    q: np.ndarray
    tcp: np.ndarray
    stage: np.ndarray

class TrajectoryPlanner:
    """Plan with a RobotKinematics instance; no ROS or controller dependencies.

    Limits are diagnostic speed/acceleration caps (rad/s, rad/s²), not certified
    hardware limits. Collision checking is intentionally not implemented.
    """
    def __init__(self, model, velocity=.15, acceleration=.3, spacing=.005):
        self.model=model
        self.velocity=float(velocity); self.acceleration=float(acceleration)
        self.spacing=float(spacing)
        if not all(np.isfinite(x) and x>0 for x in (velocity, acceleration, spacing)):
            raise ValueError('Positive finite planning parameters required')

    def check_q(self,q):
        if not np.isfinite(q).all() or np.any(q<self.model.lower-1e-8) or np.any(q>self.model.upper+1e-8):
            raise ValueError('Joint limits violated')

    def _ik_once(self,target,seed):
        rc,q,(p,r)=self.model.solve(target,seed)
        self.check_q(q)
        # rc -5 = the solver ran out of iterations before its own 1 um; the pose reached is checked here anyway
        if p>.001 or r>np.deg2rad(.2) or (rc!=0 and (rc!=-5 or p>.0002 or r>np.deg2rad(.05))):
            raise ValueError(f'IK failed: code={rc}, {p*1000:.3f} mm, {np.degrees(r):.3f} deg')
        return q

    def ik(self,target,seed,multi=False):
        """IK from seed. multi=True: if that fails, retry from other start poses (wrist flipped, then small random
        offsets) and take the solution closest to seed (smallest largest-joint move). Same limits and error checks."""
        try:
            return self._ik_once(target,seed)
        except ValueError as first:
            if not multi: raise
            seed=np.asarray(seed,float); starts=[]
            for d3 in (0.,np.pi,-np.pi):
                for d5 in (0.,np.pi,-np.pi):
                    for s4 in (1.,-1.):
                        if d3 or d5 or s4<0:
                            x=seed.copy(); x[3]+=d3; x[4]*=s4; x[5]+=d5; starts.append(x)
            rng=np.random.default_rng(0)
            starts+=[seed+rng.uniform(-.6,.6,6) for _ in range(40)]
            best=None
            for x in starts:
                try:
                    q=self._ik_once(target,np.clip(x,self.model.lower,self.model.upper))
                except (ValueError,RuntimeError):
                    continue
                cost=np.max(np.abs(q-seed))
                if best is None or cost<best[0]: best=(cost,q)
            if best is None: raise first
            return best[1]

    def cartesian_knots(self,q0,target):
        """Sample straight translation and shortest rotation, using sequential IK."""
        start=self.model.fk(q0)
        p,r=errors(start,target)
        n=max(2,int(np.ceil(p/self.spacing)),int(np.ceil(r/np.deg2rad(2))))
        if n>1000: raise ValueError('Cartesian segment too large')
        interp=Slerp([0,1],Rotation.from_matrix([start[:3,:3],target[:3,:3]]))
        qs=[q0]
        for u in np.linspace(0,1,n+1)[1:]:
            T=np.eye(4); T[:3,:3]=interp([u]).as_matrix()[0]
            T[:3,3]=(1-u)*start[:3,3]+u*target[:3,3]
            q=self.ik(T,qs[-1])
            if np.max(np.abs(q-qs[-1]))>np.deg2rad(5):
                raise ValueError('Cartesian IK discontinuity (>5 deg per knot)')
            qs.append(q)
        return np.asarray(qs),start,interp

    def sample(self,knots,stage,cart=None):
        """Clamped cubic spline, sampled derivative limits and FK path checks.

        Each segment starts/ends at zero joint velocity. Time scaling uses
        exact polynomial derivative extrema; position and Cartesian deviations
        are checked on a dense sample grid, not continuously certified.
        """
        u=np.linspace(0,1,len(knots)); spline=CubicSpline(u,knots,bc_type='clamped')
        # Exact velocity extrema: endpoints and roots of second derivative.
        c=spline.c; h=np.diff(u)[:,None]
        with np.errstate(divide='ignore',invalid='ignore'):
            root=-c[1]/(3*c[0])
        root=np.where((root>0)&(root<h)&np.isfinite(root),root,0)
        v=lambda x: 3*c[0]*x*x+2*c[1]*x+c[2]
        vmax=max(np.max(np.abs(v(x))) for x in (0,h,root))
        amax=max(np.max(np.abs(6*c[0]*x+2*c[1])) for x in (0,h))
        duration=max(.5,vmax/self.velocity,np.sqrt(amax/self.acceleration))*1.05
        count=max(101,len(knots)*10,int(np.ceil(duration*50))+1)
        if count>20000: raise ValueError('Trajectory too long')
        us=np.linspace(0,1,count); q=spline(us); self.check_q(q)
        tcp=np.asarray([self.model.fk(x) for x in q])
        if cart is not None:
            start,target,interp=cart
            desired=start[:3,3]+us[:,None]*(target[:3,3]-start[:3,3])
            pe=np.linalg.norm(tcp[:,:3,3]-desired,axis=1)
            re=(interp(us)*Rotation.from_matrix(tcp[:,:3,:3]).inv()).magnitude()
            if pe.max()>.001 or re.max()>np.deg2rad(.2):
                raise ValueError(f'Cartesian spline deviation: {pe.max()*1000:.2f} mm / {np.degrees(re.max()):.3f} deg')
        return Trajectory(us*duration,q,tcp,np.full(count,stage))

    def plan_joint_trajectory(self,q0,q1):
        """Joint-space interpolation, zero endpoint velocities."""
        self.check_q(q0); self.check_q(q1)
        return self.sample(np.array([q0,q1]),0)

    def plan_cartesian_trajectory(self,q0,target,stage=1):
        """Straight Cartesian segment with sampled IK and spline validation."""
        knots,start,interp=self.cartesian_knots(q0,target)
        return self.sample(knots,stage,(start,target,interp))

    def plan(self,q0,targets):
        """Generate current→pre→grasp→lift diagnostic trajectory, in that order."""
        self.check_q(q0)
        pre=self.ik(targets[0],q0,multi=True)
        a=self.plan_joint_trajectory(q0,pre)
        b=self.plan_cartesian_trajectory(a.q[-1],targets[1],1)
        c=self.plan_cartesian_trajectory(b.q[-1],targets[2],2)
        return Trajectory(np.r_[a.time,b.time[1:]+a.time[-1],c.time[1:]+a.time[-1]+b.time[-1]],
                          np.concatenate([a.q,b.q[1:],c.q[1:]]),
                          np.concatenate([a.tcp,b.tcp[1:],c.tcp[1:]]),
                          np.r_[a.stage,b.stage[1:],c.stage[1:]])
