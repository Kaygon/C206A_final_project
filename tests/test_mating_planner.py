"""Run from repository root: python -m unittest discover -s tests -p test_mating_planner.py.
Uses the real trajectory planner and synthetic Cartesian kinematics, not hardware.
"""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from motion_planning.mating_planner import plan_mating, target_tcp, rigid_transform

class SyntheticModel:
    lower = np.full(6,-3.)
    upper = np.full(6,3.)
    def fk(self,q):
        T=np.eye(4); T[:3,3]=q[:3]; T[:3,:3]=Rotation.from_rotvec(q[3:]).as_matrix(); return T
    def solve(self,T,seed):
        return 0,np.r_[T[:3,3],Rotation.from_matrix(T[:3,:3]).as_rotvec()],(0.,0.)

class MatingTest(unittest.TestCase):
    def setUp(self):
        self.model=SyntheticModel(); self.qg=np.zeros(6); self.ql=np.array([0,0,.1,0,0,0])
        self.delta=np.eye(4); self.delta[:3,3]=[.15,.1,0]
        self.spec={'frame':'arm_b_base','mode':'original_part_delta','transform':self.delta,'approach_direction':[0,0,2],'approach_distance_m':.05}
    def test_plan(self):
        p=plan_mating(self.model,self.qg,self.ql,self.spec)
        t=p.trajectory; np.testing.assert_allclose(t.q[0],self.ql)
        np.testing.assert_allclose(t.tcp[-1],p.T_goal,atol=1e-8)
        np.testing.assert_allclose(p.T_pre[:3,3],[.15,.1,.05]); self.assertTrue(np.all(np.diff(t.time)>0))
        np.testing.assert_array_equal(np.unique(t.stage),[3,4]); i=np.flatnonzero(t.stage==4)[0]
        np.testing.assert_allclose(t.tcp[i-1],p.T_pre,atol=1e-8)
        np.testing.assert_allclose(t.tcp[i:,:2,3],np.tile([.15,.1],(len(t.time)-i,1)),atol=1e-8)
    def test_delta_rotation(self):
        T=self.model.fk(np.array([.2,0,0,0,0,0])); D=np.eye(4); D[:3,:3]=Rotation.from_euler('z',90,degrees=True).as_matrix()
        spec={**self.spec,'transform':D}; np.testing.assert_allclose(target_tcp(T,T,spec)[:3,3],[0,.2,0],atol=1e-8)
    def test_other_modes(self):
        T=self.model.fk(self.ql)
        np.testing.assert_allclose(target_tcp(np.eye(4),T,{**self.spec,'mode':'lifted_part_delta'}),self.delta@T)
        np.testing.assert_allclose(target_tcp(np.eye(4),T,{**self.spec,'mode':'tcp_goal'}),self.delta)
    def test_bad_inputs(self):
        with self.assertRaises(ValueError): rigid_transform(np.zeros((4,4)))
        with self.assertRaises(ValueError): plan_mating(self.model,self.qg,self.ql,{**self.spec,'approach_direction':[0,0,0]})
        with self.assertRaises(ValueError): target_tcp(np.eye(4),np.eye(4),{**self.spec,'frame':'camera'})
    def test_via(self):
        via=np.eye(4); via[:3,3]=[.08,.03,.15]
        p=plan_mating(self.model,self.qg,self.ql,{**self.spec,'via_tcp_poses':[via]})
        self.assertLess(np.min(np.linalg.norm(p.trajectory.tcp[:,:3,3]-via[:3,3],axis=1)),1e-8)

if __name__=='__main__': unittest.main()
