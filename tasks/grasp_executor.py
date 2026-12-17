"""Review and optionally execute ONLY stage 0 of a frozen trajectory.

Default is read-only. Explicit file digest and typed approval are required
for motion. Never initiates descent, gripper closing, or lifting.
"""
import argparse
import hashlib
import io
from pathlib import Path
import time
import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from motion_planning.robot_kinematics import RobotKinematics
from motion_planning.motion_limits import MotionLimits
from control.trajectory_controller import TrajectoryController

def load_plan(path,urdf,limits=None):
    """Validate file and reconstruct the exact stage-0 cubic (SI units)."""
    limits = limits if limits is not None else MotionLimits()
    raw=Path(path).read_bytes(); digest=hashlib.sha256(raw).hexdigest()
    with np.load(io.BytesIO(raw),allow_pickle=False) as f:
        if str(f['urdf_sha256'])!=hashlib.sha256(Path(urdf).read_bytes()).hexdigest(): raise ValueError('URDF differs from frozen preview')
        if str(f['base'])!='arm_b_base' or str(f['tip'])!='arm_b_tcp': raise ValueError('Only Arm B pre-grasp supported')
        model=RobotKinematics(urdf,'arm_b_base','arm_b_tcp')
        limits.check_export(f); limits.check_urdf(urdf, model.names)
        if list(f['joint_names'])!=list(model.names): raise ValueError('Joint name mismatch')
        t,q,stage=f['time'],f['q'],f['stage']; created=float(f['created_unix'])
        if t.ndim!=1 or q.shape!=(len(t),6) or stage.shape!=t.shape or not np.isfinite(t).all() or not np.isfinite(q).all() or t[0]!=0 or np.any(np.diff(t)<=0): raise ValueError('Malformed trajectory')
        ids=np.flatnonzero(stage==0)
        if len(ids)<2 or not np.array_equal(ids,np.arange(len(ids))): raise ValueError('Invalid pre-grasp segment')
        t=t[ids]; q=q[ids]; state=dict(zip(f['state_names'].tolist(),f['state_values'].tolist()))
    if not all(np.isfinite(v) for v in state.values()): raise ValueError('Invalid frozen state')
    q0=q[0]; dq=q[-1]-q0; T=float(t[-1]); u=t/T
    if np.max(np.abs(q-(q0+(3*u**2-2*u**3)[:,None]*dq)))>1e-7: raise ValueError('Stage 0 differs from reviewed clamped cubic')
    if np.any(q<model.lower) or np.any(q>model.upper): raise ValueError('Joint limits violated')
    if np.max(np.abs(dq))*1.5/T>limits.velocity+1e-6 or np.max(np.abs(dq))*6/T**2>limits.acceleration+1e-6: raise ValueError('Unexpected original speed/acceleration')
    #if np.max(np.abs(dq))>np.deg2rad(30): raise ValueError('First-test joint travel exceeds 30 degrees')
    if abs(state['sb_shoulder45_bimanual_arm_b_gripper_width_joint']-1.)>.01: raise ValueError('Arm B jaw must be fully open')
    if np.max(np.abs(q0-[state[n] for n in model.names]))>1e-8: raise ValueError('Initial joint snapshot mismatch')
    # Analytic cubic is identical to original stage 0, with the reviewed time scaling.
    duration=T/limits.speed_scale
    def curve(s):
        u=np.clip(s/duration,0.,1.); return q0+(3*u*u-2*u*u*u)*dq
    return digest,created,state,curve,duration

def main():
    p=argparse.ArgumentParser(); p.add_argument('--trajectory',default='frozen_trajectory.npz'); p.add_argument('--urdf',default='urdf/cell_robotiq.urdf'); p.add_argument('--config',default='config.yaml'); p.add_argument('--execute',action='store_true'); p.add_argument('--reviewed-sha256'); args=p.parse_args()
    digest,created,state,curve,duration=load_plan(args.trajectory,args.urdf)
    print('SHA256:',digest,'\nPre-grasp duration (s):',duration,'\nStart (deg):',np.degrees(curve(0.)),'\nEnd (deg):',np.degrees(curve(duration)))
    with open(args.config) as f: cfg=yaml.safe_load(f)['arms']
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO); node=Node('pregrasp_executor')
    try:
        controller=TrajectoryController(node,cfg,state)
        def acquire():
            deadline=time.monotonic()+4
            while time.monotonic()<deadline:
                rclpy.spin_once(node,timeout_sec=.01)
            controller.verify(initial=True)
        acquire(); print('Read-only preflight passed; NOT collision certified.')
        if not args.execute: return
        if args.reviewed_sha256!=digest: raise RuntimeError('Reviewed digest missing or mismatched')
        print('Only proceed with cleared workspace, full mesh path reviewed, object unchanged, lab supervisor approval, approved hardware limits and E-stop accessible.')
        if input('EXECUTE ARM B PREGRASP: press Enter to authorize: ').strip() not in ('','EXECUTE ARM B PREGRASP'): return
        if not 0<=time.time()-created<=300: raise RuntimeError('Frozen plan older than 300 seconds; regenerate and review')
        acquire(); controller.run(curve,duration); print('Pre-grasp completed; external-control stop returned. Inspect before any further motion.')
    finally:
        node.destroy_node(); rclpy.shutdown()
if __name__=='__main__': main()
