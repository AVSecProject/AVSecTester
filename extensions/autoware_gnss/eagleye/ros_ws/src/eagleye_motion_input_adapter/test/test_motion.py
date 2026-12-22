import unittest,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from eagleye_motion_input_adapter.motion import add_lateral_motion
class MotionInvariants(unittest.TestCase):
 def test_east_body_left_is_north(self):
  x,y,l=add_lateral_motion(4,0,4,-.06,math.pi/2);self.assertAlmostEqual(x,4);self.assertAlmostEqual(y,-.06);self.assertAlmostEqual(l,-.06)
 def test_north_body_left_is_west(self):
  x,y,l=add_lateral_motion(0,4,-.2,4,0);self.assertAlmostEqual(x,-.2);self.assertAlmostEqual(y,4);self.assertAlmostEqual(l,.2)
 def test_rotation_equivariance_and_forward_preservation(self):
  for yaw in [-2,-.7,0,.5,2.8]:
   h=math.pi/2-yaw;c,s=math.cos(yaw),math.sin(yaw);x,y,l=add_lateral_motion(4*c,4*s,4*c+.1*s,4*s-.1*c,h);self.assertAlmostEqual(c*x+s*y,4);self.assertAlmostEqual(-s*x+c*y,-.1)
 def test_zero_lateral_is_identity(self):
  for yaw in [-2,0,2]:
   h=math.pi/2-yaw;x,y,l=add_lateral_motion(4*math.cos(yaw),4*math.sin(yaw),5*math.cos(yaw),5*math.sin(yaw),h);self.assertAlmostEqual(x,4*math.cos(yaw));self.assertAlmostEqual(y,4*math.sin(yaw))
 def test_inactive_does_not_move(self):self.assertEqual(add_lateral_motion(0,0,1,1,0),(0,0,0))
 def test_nonfinite_rejected(self):
  with self.assertRaises(ValueError):add_lateral_motion(4,0,float('nan'),0,0)
if __name__=='__main__':unittest.main()
