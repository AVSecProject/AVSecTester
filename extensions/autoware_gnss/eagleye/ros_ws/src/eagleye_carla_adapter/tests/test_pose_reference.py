import unittest
import numpy as np
from eagleye_carla_adapter.pose_reference import antenna_to_base, StartupPoseGuard


class ReferencePointTest(unittest.TestCase):
    def test_estimated_rotation_and_translation(self):
        q=[0,0,2**-.5,2**-.5]
        p,c=antenna_to_base([10,21,2],q,np.eye(6),[1,0,2])
        np.testing.assert_allclose(p,[10,20,0],atol=1e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(c).min(),-1e-12)

    def test_yaw_covariance_and_cross_covariance_propagate(self):
        c=np.zeros((6,6));c[5,5]=.04
        _,out=antenna_to_base([1,0,0],[0,0,0,1],c,[1,0,0])
        self.assertAlmostEqual(out[1,1],.04)
        self.assertAlmostEqual(out[1,5],-.04)

    def test_position_only_offset_is_not_removed(self):
        p=np.array([4.,8.,2.]);offset=np.array([0.,1.,0.]);q=[0,0,.6,.8]
        a,_=antenna_to_base(p,q,np.eye(6),[.8,0,1.8])
        b,_=antenna_to_base(p+offset,q,np.eye(6),[.8,0,1.8])
        np.testing.assert_allclose(b-a,offset,atol=1e-12)

    def test_bad_covariance_or_orientation_rejected(self):
        with self.assertRaises(ValueError):antenna_to_base([0,0,0],[0,0,0,0],np.eye(6),[0,0,0])
        with self.assertRaises(ValueError):antenna_to_base([0,0,0],[0,0,0,1],-np.eye(6),[0,0,0])


class StartupGuardTest(unittest.TestCase):
    def test_known_second_frame_anomaly_does_not_poison_anchor(self):
        g=StartupPoseGuard()
        self.assertTrue(g.accept(100,[70,170,0],100,[70,170,0])[0])
        self.assertFalse(g.accept(100.05,[140,340,0],100.05,[70.2,170,0])[0])
        self.assertTrue(g.accept(100.1,[70.4,170,0],100.1,[70.4,170,0])[0])

    def test_expired_guard_does_not_hide_later_attack(self):
        g=StartupPoseGuard();g.accept(100,[0,0,0],100,[0,0,0])
        self.assertTrue(g.accept(105,[0,100,0])[0])
        self.assertTrue(g.accept(106,[0,-100,0])[0])

    def test_initial_bad_first_sample_and_missing_reference(self):
        g=StartupPoseGuard()
        self.assertFalse(g.accept(100,[100,200,0],100,[0,0,0])[0])
        self.assertTrue(g.accept(100.05,[0,0,0],100.05,[0,0,0])[0])
        self.assertFalse(g.accept(100.1,[0,0,0])[0])


if __name__=='__main__':unittest.main()
