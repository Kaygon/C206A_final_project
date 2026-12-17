"""Read-only by default. Execute reviewed descent, closure, lift with separate gates."""
import argparse, time
import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from motion_planning.remaining_plan import RemainingPlan
from control.remaining_controller import RemainingController

def main():
    p=argparse.ArgumentParser(); p.add_argument('--trajectory',default='frozen_trajectory.npz'); p.add_argument('--urdf',default='urdf/cell_robotiq.urdf'); p.add_argument('--config',default='config.yaml'); p.add_argument('--execute',action='store_true'); p.add_argument('--reviewed-sha256'); p.add_argument('--close-target',type=float); p.add_argument('--gripper-speed',type=float,default=.1); p.add_argument('--contact-window',type=float,nargs=2); a=p.parse_args()
    plan=RemainingPlan(a.trajectory,a.urdf); print('SHA256:',plan.digest,'\nOriginal plan age (s):',round(time.time()-plan.created,1))
    for i in (1,2): print('Stage',i,'duration (s):',plan.duration(i),'start/end (deg):',np.degrees(plan.curve(i,0)),np.degrees(plan.curve(i,plan.duration(i))))
    with open(a.config) as f: cfg=yaml.safe_load(f)['arms']
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO); node=Node('complete_grasp')
    try:
        c=RemainingController(node,cfg,plan.state); c.set_start(plan.curve(1,0),1.); c.acquire(); print('Read-only preflight passed at pre-grasp; NOT collision certified.')
        if not a.execute: return
        if a.reviewed_sha256!=plan.digest: raise ValueError('Reviewed digest mismatch')
        if a.close_target is None or a.contact_window is None: raise ValueError('Explicit measured/approved jaw target and expected position window required')
        if not all(np.isfinite(v) for v in [a.close_target,a.gripper_speed,*a.contact_window]) or not 0<=a.close_target<=a.contact_window[0]<=a.contact_window[1]<.99 or not 0<a.gripper_speed<=.2: raise ValueError('Invalid gripper parameters')
        print('Existing plan may be old. Revalidate the ORIGINAL object pose and remaining full-mesh preview now; confirm no workspace changes, supervisor approval, approved hardware gripping settings, E-stop readiness. No automatic replanning.')
        def gate(label):
            if input(label+': press Enter to continue, anything else aborts: ').strip() not in ('',label): raise RuntimeError('Operator aborted; no further stage')
        gate('EXECUTE ARM B DESCENT'); c.acquire(); c.move(lambda t:plan.curve(1,t),plan.duration(1)); print('Descent completed; inspect fingertip placement.')
        c.set_start(plan.curve(2,0),1.); c.acquire(); gate('EXECUTE ARM B GRASP'); c.acquire(); g=c.close(a.close_target,a.gripper_speed,a.contact_window); print('Observed jaw fraction:',g,'Position only; no verified gripping force. Check actual retention and that gripper holds after session stop.')
        c.set_start(plan.curve(2,0),g); c.acquire(); gate('EXECUTE ARM B LIFT'); c.acquire(); c.move(lambda t:plan.curve(2,t),plan.duration(2)); print('Lift completed. Inspect retained object; no automatic release.')
    finally: node.destroy_node(); rclpy.shutdown()
if __name__=='__main__': main()
