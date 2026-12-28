"""Geometry and causal edge-case checks for the opt-in synthetic candidate."""
import unittest
import numpy as np
from eagleye_carla_adapter.planar_reference import PlanarReference,wrap

class PlanarReferenceTests(unittest.TestCase):
 def test_inverse_rigid_motion_and_attack_transfer(self):
  rng=np.random.default_rng(7)
  for _ in range(150):
   yaw=rng.uniform(-np.pi,np.pi);u=rng.choice([-1,1])*rng.uniform(3,10);w=rng.uniform(-.3,.3);lever=rng.uniform(-1,1,2);base=rng.normal(size=3);c,s=np.cos(yaw),np.sin(yaw);R=np.array([[c,-s],[s,c]]);p=base.copy();p[:2]+=R@lever;p[2]+=1.8;v=np.r_[R@np.array([u-w*lever[1],w*lever[0]]),.15]
   model=PlanarReference(*lever);r=model.update(10**9,p,v,u,w);self.assertIsNotNone(r);np.testing.assert_allclose(r['position'][:2],base[:2],atol=1e-12);np.testing.assert_allclose(r['velocity'][:2],R@[u,0],atol=1e-12);self.assertAlmostEqual(wrap(r['yaw']-yaw),0,places=12);self.assertEqual(r['position'][2],p[2]);self.assertEqual(r['velocity'][2],v[2])
   offset=np.array([.6,-.8,0.]);shifted=PlanarReference(*lever).update(10**9,p+offset,v,u,w);np.testing.assert_allclose(shifted['position']-r['position'],offset,atol=1e-12)
 def test_no_stationary_heading_fabrication_and_causal_low_speed(self):
  m=PlanarReference(.8,0);self.assertIsNone(m.update(10**9,[1,2,3],[0,0,0],0,0));r=m.update(1_050_000_000,[1,2,3],[4,.08,0],4,.1);before=r['yaw'];r=m.update(1_100_000_000,[1,2,3],[0,0,0],0,.2);self.assertAlmostEqual(wrap(r['yaw']-before),.005,places=12);self.assertEqual(r['yaw_source'],'causal_gyro_propagation');self.assertIsNone(m.update(2_000_000_000,[1,2,3],[0,0,0],0,0))
 def test_reject_bad_time_and_values(self):
  m=PlanarReference(.8,0);m.update(10**9,[1,2,3],[4,0,0],4,0)
  with self.assertRaises(ValueError):m.update(10**9,[1,2,3],[4,0,0],4,0)
  with self.assertRaises(ValueError):PlanarReference(.8,0).update(10**9,[1,float('nan'),3],[4,0,0],4,0)
if __name__=='__main__':unittest.main()
