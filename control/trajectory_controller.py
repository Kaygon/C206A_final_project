"""Single-arm pre-grasp execution adapter. No automatic motion on import/startup.

Uses the starter's external-control joint protocol. Software checks are not
safety-rated; hardware E-stop, supervised workspace review and approved robot
safety settings are prerequisites. Never run alongside another motion client.
"""
import collections
import gc
import os
import json
import time
import urllib.request
import numpy as np
from sensor_msgs.msg import JointState
from rclpy.qos import QoSProfile, ReliabilityPolicy
import rclpy
from .arm_controller import ArmController
from . import one_arm

NAMES=tuple(f'joint{i}' for i in range(6))

def late(dt, t=None):
    """Text for a missed 5 ms-loop deadline: how long the tick took and how busy the computer was."""
    try:
        load = f', CPU load {os.getloadavg()[0]:.1f} on {os.cpu_count()} cores'
    except OSError:
        load = ''
    return (f'Streaming loop missed 50 ms deadline (one tick took {dt * 1000:.0f} ms'
            + (f', {t:.1f} s into the move' if t is not None else '') + load + ')')

def quiet_gc():
    """Before a 5 ms streaming loop: collect once now and move every existing object out of the collector's
    view (gc.freeze), so a garbage collection during the loop only scans the few new objects and cannot stall a
    tick (the loop stops the arm on any tick > 50 ms)."""
    gc.collect()
    gc.freeze()

def drain(node, budget_s=.002, max_n=48):
    """Handle the waiting callbacks, not just one, bounded by budget_s so the 5 ms tick holds. rclpy.spin_once
    runs ONE callback; with ~18 feedback subscriptions at 200 Hz one per tick falls behind, so the external and
    hardware joint streams were read at different ages ('External/hardware disagreement', stale feedback)."""
    end = time.monotonic() + budget_s
    for _ in range(max_n):
        rclpy.spin_once(node, timeout_sec=0)
        if time.monotonic() >= end:
            break

class TrajectoryController:
    """Execute a reviewed, bounded pre-grasp curve with fresh feedback.

    Args: node: ROS2 node; cfg: arms entries from config.yaml; frozen: mapping
    of URDF joint names to radians (jaw joints are unitless). Only Arm B is
    commanded; both arms are monitored. No gripper commands are created.
    """
    def __init__(self,node,cfg,frozen):
        self.node=node; self.cfg=cfg; self.frozen=frozen
        self.arms={a:ArmController(node,cfg[a]) for a in ('arm_a','arm_b')}
        self.active=False
        self.pub=None
        # Defaults keep the original behaviour. Smooth mode (tasks/pick_and_place.py) shortens the holds.
        self.hold_before=1.     # s at curve(0) before moving
        self.hold_after=2.      # s at most after the curve ends (leaves early once the arm has arrived)
        self.track_lag_s=.35     # tracking check: actual q must be near a command sent within this window
        self.max_rate=None      # rad/s of the curve; if set, the per-tick step check scales with the tick time
    def request(self,endpoint,body):
        a=self.cfg['arm_b']; req=urllib.request.Request(a['url'].rstrip('/')+'/api/v1/'+endpoint,data=json.dumps(body).encode(),method='POST',headers={'Authorization':'Bearer '+a['token'],'robot_kind':'live','Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=3) as response: return response.read()
    def snapshot(self,arm):
        a=self.arms[arm]; q=a.snapshot(.3)
        if a.hardware[2]!=NAMES: raise RuntimeError('Unexpected hardware joint names')
        if a.external is None or time.monotonic()-a.external[0]>.3: raise RuntimeError('Stale external joint feedback '+arm)
        # the two feedback streams are sampled at slightly different times: at speed they differ by speed x lag
        tol=.03+(getattr(self,'max_rate',None) or 0.)*.12
        if np.max(np.abs(a.external[1]-q))>tol: raise RuntimeError(f'External/hardware disagreement {arm} ({np.max(np.abs(a.external[1]-q)):.3f} rad > {tol:.3f})')
        if a.gripper is None or time.monotonic()-a.gripper[0]>.3: raise RuntimeError('Stale gripper feedback '+arm)
        if not 0<=a.gripper[1]<=1: raise RuntimeError('Unexpected gripper feedback')
        return q,a.gripper[1]
    def reference(self,arm):
        prefix='sb_shoulder45_bimanual_'+arm
        return np.array([self.frozen[prefix+'_joint'+str(i)] for i in range(6)]),self.frozen[prefix+'_gripper_width_joint']
    def verify(self,target=None,initial=False):
        """Check both arms and unchanged jaw states; target is last sent q."""
        for arm in self.arms:
            q,g=self.snapshot(arm); ref,grip=self.reference(arm)
            if abs(g-grip)>.01: raise RuntimeError('Gripper state changed '+arm)
            if arm=='arm_a' or initial:
                if np.max(np.abs(q-ref))>.003: raise RuntimeError('Frozen configuration changed '+arm)
            elif target is not None:
                # target: last sent q, or (N,6) commands sent in the last lag window. The arm follows the stream
                # ~0.1-0.2 s late, so at speed it is legitimately behind the newest command; it must still be
                # within 0.03 rad of SOME recent command (= on the commanded path), else stop.
                err=np.min(np.max(np.abs(np.atleast_2d(target)-q),axis=1))
                if err>.03: raise RuntimeError(f'Tracking error exceeds 0.03 rad ({err:.3f} rad off the commanded path)')
    def publish(self,q):
        msg=JointState(); msg.header.stamp=self.node.get_clock().now().to_msg(); msg.name=list(NAMES); msg.position=list(map(float,q)); self.pub.publish(msg)
    def run(self,curve,duration):
        """Stream stage 0 only; curve accepts elapsed seconds, returns six radians.

        Must be called only after operator approval. Abort on stale feedback,
        tracking error, stationary arm movement or excessive loop delay.
        """
        self.verify(initial=True); q0=curve(0.); last=q0.copy()
        one_arm.require_alone(self); guard=one_arm.GapGuard(self,self.max_rate)  # one arm at a time
        self.pub=self.node.create_publisher(JointState,self.arms['arm_b'].prefix+'/external/joints',QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE))
        if self.node.count_publishers(self.arms['arm_b'].prefix+'/external/joints')>1: raise RuntimeError('Another command publisher exists')
        quiet_gc()
        try:
            self.active=True  # stop attempted even if HTTP start result is uncertain
            self.request('external-control/start',{'controlledBy':'rosJazzy','streamType':'joints'})
            # Drain callbacks and require fresh samples before movement.
            start=time.monotonic(); previous=start; hb=self.hold_before; end_q=curve(duration); settled=0
            recent=collections.deque([(start,q0.copy())])
            while rclpy.ok():
                now=time.monotonic(); elapsed=now-start; dt=now-previous
                if dt>.05: raise RuntimeError(late(dt,elapsed))
                previous=now
                drain(self.node)
                while len(recent)>1 and now-recent[0][0]>self.track_lag_s: recent.popleft()
                self.verify(np.array([r[1] for r in recent]),initial=elapsed<min(hb,1.))
                guard.tick()
                q=curve(np.clip(elapsed-hb,0.,duration))
                # A late tick only means a proportionally larger step of the same smooth curve.
                step_cap=.004 if self.max_rate is None else max(.004,1.5*self.max_rate*dt)
                if np.max(np.abs(q-last))>step_cap: raise RuntimeError('Command increment too large')
                self.publish(q); last=q; recent.append((now,q))
                if elapsed>=duration+hb+self.hold_after: break
                # leave early only once the arm has truly settled on the end pose (< 0.0005 rad ~ 0.4 mm)
                if elapsed>=duration+hb+.15:
                    err=np.max(np.abs(self.snapshot('arm_b')[0]-end_q))
                    settled=settled+1 if err<=.0005 else 0
                    if settled>=20: break
                time.sleep(max(0.,.005-(time.monotonic()-now)))
            if not rclpy.ok(): raise RuntimeError('ROS shutdown during execution')
            actual,_=self.snapshot('arm_b')
            if np.max(np.abs(actual-curve(duration)))>.005: raise RuntimeError('Final position not reached')
            self.end_error=float(np.max(np.abs(actual-curve(duration))))
        finally:
            if self.active:
                try: self.request('external-control/stop',{})
                except Exception as exc:
                    self.node.get_logger().error('STOP REQUEST FAILED: use hardware emergency stop immediately')
                    raise RuntimeError('Stop not confirmed') from exc
                finally: self.active=False
