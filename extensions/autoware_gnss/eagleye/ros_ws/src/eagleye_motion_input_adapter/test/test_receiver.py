import unittest,sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from eagleye_motion_input_adapter.receiver import CausalAntennaVelocity
class ReceiverInvariants(unittest.TestCase):
 def test_nonuniform_quadratic_exact_derivative(self):
  k=CausalAntennaVelocity()
  for t in [1,1.04,1.11]:v,q=k.add(t,[3*t*t+2*t+7,-t*t+4*t,5],[0,0,0])
  self.assertEqual(q,'causal_quadratic');self.assertAlmostEqual(v[0],6*t+2,places=10);self.assertAlmostEqual(v[1],-2*t+4,places=10);self.assertAlmostEqual(v[2],0,places=10)
 def test_translation_and_time_origin_invariant(self):
  a=CausalAntennaVelocity();b=CausalAntennaVelocity()
  for t in [0,.05,.1]:v,_=a.add(t,[4*t,-.2*t,0],[0]*3);w,_=b.add(t+300,[100+4*t,20-.2*t,5],[0]*3)
  for x,y in zip(v,w):self.assertAlmostEqual(x,y,places=9)
 def test_constant_motion_not_postphysics_endpoint(self):
  k=CausalAntennaVelocity()
  for t in [0,.05,.1]:v,q=k.add(t,[3.99*t,0,0],[4,0,0])
  self.assertAlmostEqual(v[0],3.99);self.assertNotEqual(v[0],4)
 def test_circular_rigid_point_velocity_accuracy(self):
  k=CausalAntennaVelocity();omega=.2
  for t in [0,.05,.1]:v,q=k.add(t,[math.cos(omega*t),math.sin(omega*t),0],[0]*3)
  target=[-omega*math.sin(omega*t),omega*math.cos(omega*t),0]
  self.assertLess(math.sqrt(sum((x-y)**2 for x,y in zip(v,target))),1e-5)
 def test_bootstrap_reset_and_duplicate(self):
  k=CausalAntennaVelocity();a=k.add(0,[0]*3,[1,2,3]);self.assertEqual(a,((1,2,3),'api_bootstrap'));self.assertEqual(k.add(0,[0]*3,[4]*3),a)
  k.add(.05,[0]*3,[1]*3);self.assertEqual(k.add(1,[0]*3,[2]*3),((2,2,2),'api_bootstrap'))
 def test_invalid_rejected(self):
  with self.assertRaises(ValueError):CausalAntennaVelocity().add(0,[float('nan'),0,0],[0]*3)
if __name__=='__main__':unittest.main()
