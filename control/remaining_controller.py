"""Stage-wise adapter for the already tested Standard Bots joint interface.

No motion on construction. Gripper position is not contact/force feedback.
All stages require explicit authorization in the task layer.
"""
import time
import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from .trajectory_controller import TrajectoryController, drain, late, quiet_gc

class RemainingController(TrajectoryController):
    def set_start(self,q,g):
        # Update only Arm B reference; Arm A remains tied to original snapshot.
        p='sb_shoulder45_bimanual_arm_b'; self.frozen=dict(self.frozen)
        for i,v in enumerate(q): self.frozen[p+'_joint'+str(i)]=float(v)
        self.frozen[p+'_gripper_width_joint']=float(g)
    def acquire(self,seconds=None):
        seconds=getattr(self,'acquire_s',1.5) if seconds is None else seconds
        end=time.monotonic()+seconds
        while rclpy.ok() and time.monotonic()<end: rclpy.spin_once(self.node,timeout_sec=.005)
        self.verify(initial=True)
    def move(self,curve,duration):
        try: self.run(curve,duration)
        finally:
            if self.pub is not None: self.node.destroy_publisher(self.pub); self.pub=None
    def close(self,target,speed,window,timeout=12.):
        """Hold arm at grasp pose, send one bounded jaw command, monitor position.

        target/speed/window are unitless fractions. Returns observed stationary
        jaw position; does NOT assert force, contact, or secure grasp.
        """
        self.verify(initial=True); q0,g0=self.reference('arm_b')
        if not 0<=target<g0 or not 0<speed<=.2 or not target<=window[0]<=window[1]<g0: raise ValueError('Invalid close parameters')
        prefix=self.arms['arm_b'].prefix; jt=prefix+'/external/joints'; gt=prefix+'/external/gripper'
        self.pub=self.node.create_publisher(JointState,jt,QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE))
        gp=self.node.create_publisher(Float64MultiArray,gt,QoSProfile(depth=10,reliability=ReliabilityPolicy.RELIABLE))
        sent=False; result=None
        quiet_gc()
        try:
            if self.node.count_publishers(jt)>1 or self.node.count_publishers(gt)>1: raise RuntimeError('Another command publisher exists')
            self.active=True; self.request('external-control/start',{'controlledBy':'rosJazzy','streamType':'joints'})
            start=previous=time.monotonic(); stable_since=None; anchor=g0
            while rclpy.ok():
                now=time.monotonic(); elapsed=now-start
                if now-previous>.05: raise RuntimeError(late(now-previous,elapsed))
                previous=now; drain(self.node)
                qa,ga=self.snapshot('arm_a'); ra,rg=self.reference('arm_a'); qb,g=self.snapshot('arm_b')
                if np.max(np.abs(qa-ra))>.003 or abs(ga-rg)>.01 or np.max(np.abs(qb-q0))>.03: raise RuntimeError('Arm/standby gripper moved unexpectedly')
                if not sent and abs(g-g0)>.01: raise RuntimeError('Gripper changed before command')
                self.publish(q0)
                if elapsed>=self.hold_before and not sent:
                    if gp.get_subscription_count()==0: raise RuntimeError('No gripper command subscriber')
                    gp.publish(Float64MultiArray(data=[float(target),float(speed)])); sent=True; stable_since=now; anchor=g
                if sent:
                    if g<target-.02 or g>g0+.02: raise RuntimeError('Unexpected jaw travel')
                    if abs(g-anchor)>.003: stable_since=now; anchor=g
                    if window[0]<=g<=window[1] and now-stable_since>=.8 and elapsed>=self.hold_before+1.: result=g; break
                    if elapsed>=timeout+1.: raise RuntimeError('Jaw did not settle in expected window; inspect manually')
                time.sleep(max(0.,.005-(time.monotonic()-now)))
            if result is None: raise RuntimeError('Gripper stage interrupted')
        finally:
            try:
                if self.active:
                    try: self.request('external-control/stop',{})
                    except Exception as exc: raise RuntimeError('STOP NOT CONFIRMED; use hardware emergency stop') from exc
                    finally: self.active=False
            finally:
                self.node.destroy_publisher(gp); self.node.destroy_publisher(self.pub); self.pub=None
        return result
