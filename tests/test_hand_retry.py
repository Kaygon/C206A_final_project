"""No ROS or hardware. Exercise solver fallback and hand tracking rejection paths."""
import sys
import time
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

import numpy as np

from tasks import hand_retry as retry


class Retry(unittest.TestCase):
    def setUp(self):
        self.q = np.zeros(6)
        self.T = np.eye(4)
        self.T[:3, 3] = [1.205, .579, .271]
        self.d = dict(source='track', stamp=10., hand='-x', tilt_deg=9., fit=.80, still_s=6.2, T=self.T)
        self.a = Obj(still_s=2., max_tilt=50., table_z=.082, min_grasp_h=.10, grasp_fit=.7,
                     max_jump=.6, max_wrist_z=.92, standoff=.18, insertion=.007, frame_margin=.03,
                     approach_vmax=.2, velocity=.5, follow_amax=.8, approach_mps=.05,
                     max_opening=.08, grasp_offset=.015, pre_gap=.06, abort_move_m=.015)
        self.ho = Mock(a=self.a, a_zone=True, T_wb=np.eye(4), T_bw=np.eye(4),
                       box=np.array([.15,1.38,.15,1.56,.23,.80]),
                       model=Obj(fk=Mock(),lower=np.full(6,-5.),upper=np.full(6,5.)))
        self.ho.wrist_top.return_value = .80
        self.ho.b_in_zone.return_value = False
        self.ho.boxes.path_problem.return_value = self.ho.boxes.ceiling_problem.return_value = None
        self.ho.link.node.get_clock().now.return_value.nanoseconds = 10400000000
        self.G = self.T.copy()
        self.G[:3,:3] = np.diag([1.,-1.,-1.])
        self.G[2,3] -= .007
        self.st = {'arm_a_joint'+str(i): 0. for i in range(6)}
        self.ho.state.return_value = self.st.copy()
        self.ho.here.return_value = self.q.copy(), 1.
        self.ho.c.snapshot.return_value = self.ho.here.return_value
        self.ho.link.plate.return_value = dict(self.d, stamp=10.3)
        self.traj = Obj(q=np.array([self.q,self.q+.1]),tcp=np.stack([self.T]*2))
        self.traj.tcp[:,2,3] += .2
        self.ho.tcp_world.return_value = self.traj.tcp[0]
        self.ho.planner.plan_joint_trajectory.return_value = self.traj
        self.ho.planner.plan_cartesian_trajectory.return_value = self.traj
        self.modules = {'tasks.full_place': Obj(PREFIX='',gate=Mock(),stage_curve=lambda *a:(lambda t:self.q,1.)),
                        'perception': Obj(plate_geometry=Obj(grasp_pose=lambda *a:(self.G,.074)))}

    def test_logged_track_and_rejections(self):
        self.assertTrue(retry.stable(self.a,self.d,10.4))
        for key,bad in [('hand','?'),('hand','side'),('source','coarse'),('stamp',8.),
                        ('stamp',11.),('fit',.68),('tilt_deg',56.),('still_s',1.9),('lost',True)]:
            self.assertFalse(retry.stable(self.a,dict(self.d,**{key:bad}),10.4))
        self.assertFalse(retry.stable(self.a,None,10.4))

    def test_alternate_roll_distance_and_seed(self):
        def solve(goal, seed):
            if goal[0,0] > 0 or seed[4] < .3 or goal[2,3] < .47:
                raise ValueError('no IK')
            return self.q + (.1 if goal[2,3] > .50 else .25)
        self.ho.ik_world.side_effect = solve
        options = retry.candidates(self.ho,self.q,self.T,self.G,retry.Counter())
        self.assertEqual(len(options),2)
        self.assertEqual(options[0][2:],(.24,True))
        self.assertAlmostEqual(options[0][0],.1)

    def test_jump_and_height_not_relaxed(self):
        self.ho.ik_world.return_value = self.q + .61
        self.assertFalse(retry.candidates(self.ho,self.q,self.T,self.G,retry.Counter()))
        self.ho.ik_world.return_value = self.q
        self.ho.wrist_top.return_value = .93
        self.assertFalse(retry.candidates(self.ho,self.q,self.T,self.G,retry.Counter()))

    def test_plan_checks_three_legs(self):
        self.ho.ik_world.return_value = self.q + .1
        with patch.dict(sys.modules,self.modules):
            retry.plan(self.ho,self.d)
            self.assertEqual(self.ho.boxes.path_problem.call_count,3)
            self.assertEqual(self.ho.boxes.ceiling_problem.call_count,3)
            for fn, value in [(self.ho.boxes.path_problem,'gap'),(self.ho.boxes.ceiling_problem,'frame'),
                              (self.ho.b_in_zone,True)]:
                old = fn.return_value
                fn.return_value = value
                with self.assertRaises(ValueError):
                    retry.plan(self.ho,self.d)
                fn.return_value = old
        self.ho.c.servo.assert_not_called()

    def align(self):
        with patch.dict(sys.modules,self.modules):
            retry.align_once(self.ho,self.d,(self.traj,self.st,.15),time.monotonic()+10)

    def test_no_motion_after_stale_frame_or_new_hand(self):
        for sample in [None,self.d,dict(self.d,stamp=10.3,hand='+x'),dict(self.d,stamp=10.3,fit=.4)]:
            self.ho.link.plate.return_value = sample
            with self.assertRaises(RuntimeError):
                self.align()
        self.ho.c.servo.assert_not_called()

    def test_controller_abort_not_retried(self):
        self.ho.c.servo.return_value = 'abort', self.q
        with self.assertRaisesRegex(RuntimeError,'abort'):
            self.align()
        self.ho.c.servo.assert_called_once()

    def test_motion_during_alignment(self):
        def servo(goal,done,**kw):
            moved = self.T.copy()
            moved[0,3] += .012
            self.ho.link.plate.return_value = dict(self.d,stamp=10.35,T=moved)
            return done(self.q,self.q,self.q,1.), self.q
        self.ho.c.servo.side_effect = servo
        with self.assertRaisesRegex(RuntimeError,'moved'):
            self.align()

    def test_reject_end_flip(self):
        T = self.T.copy()
        T[:3,:2] *= -1
        self.assertFalse(retry.same_pose(self.d,dict(self.d,T=T),.01,5.))

    def test_fresh_confirmed_alignment(self):
        def servo(goal, done, **kw):
            self.assertIsNone(done(self.q, self.q, goal(self.q, 0.), 0.))
            return done(self.traj.q[-1], self.q, goal(self.q, 1.), 2.), self.traj.q[-1]
        self.ho.c.servo.side_effect = servo
        self.align()
        self.ho.c.servo.assert_called_once()
        self.modules['tasks.full_place'].gate.assert_called_once()
        self.ho.c.close_watch.assert_not_called()

    def test_no_solution_stays_open(self):
        self.ho.ik_world.side_effect = ValueError('no IK')
        with patch.dict(sys.modules, self.modules), self.assertRaisesRegex(ValueError,'IK x66'):
            retry.plan(self.ho, self.d)
        self.ho.c.servo.assert_not_called()
        self.ho.c.close_watch.assert_not_called()
