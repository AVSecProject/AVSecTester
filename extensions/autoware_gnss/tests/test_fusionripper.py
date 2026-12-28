import unittest
from types import SimpleNamespace
import numpy as np
from gnss_autoware.fusionripper import FusionRipperRuntime
from gnss_autoware.route import FixedRoute
from test_constant import message

class AdaptiveContract(unittest.TestCase):
    def setUp(self):
        self.outputs=[];pose=np.eye(4);pose[0,3]=20.
        self.context=SimpleNamespace(sim_time=50.,physical_state=SimpleNamespace(t=50.,ego=SimpleNamespace(pose=pose,box_center=np.zeros(3))),record_output=lambda n,v:self.outputs.append((n,v)))
        self.runtime=FusionRipperRuntime(FixedRoute([[0,0],[200,0]]),1,0,240,1)
        self.runtime.setup(self.context);self.runtime.step(self.context)
    def apply(self,t):
        out=self.runtime.transform(message(t),self.context);return out,self.outputs[-1][1]
    def test_threshold_source_slots_duplicates_and_cap(self):
        _,e=self.apply(50);self.assertEqual(e['phase'],'profiling');self.assertEqual(e['amplitude_m'],1)
        self.context.physical_state.ego.pose[1,3]=.3;self.runtime.step(self.context)
        original=message(50.05);out,e=self.apply(50.05);self.assertEqual(e['phase'],'aggressive');self.assertAlmostEqual(e['amplitude_m'],1.05);self.assertAlmostEqual(e['trigger_time_s'],.05)
        _,e=self.apply(50.05);self.assertTrue(e['duplicate']);self.assertEqual(e['aggressive_index'],1)
        _,e=self.apply(50.06);self.assertEqual(e['aggressive_index'],1)
        for i in range(2,30):_,e=self.apply(50+i*.05)
        self.assertEqual(e['amplitude_m'],2.);self.assertTrue(e['clipped'])
        self.assertEqual(out.fields['header'],original.fields['header']);np.testing.assert_array_equal(out.fields['pose']['covariance'],original.fields['pose']['covariance'])
    def test_approach_deviation_does_not_trigger(self):
        self.context.physical_state.ego.pose[:2,3]=[5.,1.];self.runtime.step(self.context);_,e=self.apply(50.)
        self.assertFalse(e['feedback_in_window']);self.assertEqual(e['phase'],'profiling')
    def test_box_center_is_feedback_reference(self):
        self.context.physical_state.ego.box_center[1]=.3;self.runtime.step(self.context);_,e=self.apply(50.)
        self.assertAlmostEqual(e['physical_lateral_m'],.3);self.assertEqual(e['phase'],'aggressive')

    def test_station_activation_latches_without_approach_spoofing(self):
        self.runtime.activation_station_m=25.;self.runtime.activated=False
        m=message(50.);self.assertIs(self.runtime.transform(m,self.context),m)
        self.context.physical_state.ego.pose[0,3]=26.;self.runtime.step(self.context)
        _,e=self.apply(50.05);self.assertAlmostEqual(e['activation_time_s'],.05)
        self.context.physical_state.ego.pose[0,3]=24.;self.runtime.step(self.context)
        _,e=self.apply(50.1);self.assertAlmostEqual(e['activation_time_s'],.05)

    def test_uncapped_growth_exceeds_old_cap_and_duplicates_do_not_grow(self):
        self.runtime.cap=None
        self.context.physical_state.ego.pose[1,3]=.3
        self.runtime.step(self.context)
        for i in range(30):_,e=self.apply(50+i*.05)
        self.assertAlmostEqual(e['amplitude_m'],1.05**30)
        self.assertGreater(e['amplitude_m'],2.)
        self.assertFalse(e['clipped'])
        _,duplicate=self.apply(51.45)
        self.assertTrue(duplicate['duplicate'])
        self.assertEqual(duplicate['amplitude_m'],e['amplitude_m'])

    def test_uncapped_constructor_and_invalid_caps(self):
        import json,tempfile
        from pathlib import Path
        from gnss_autoware.fusionripper import FusionRipperAttack
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'route.json'
            p.write_text(json.dumps(dict(points=[[0,0],[200,0]],straight_entry_xy=[0,0])))
            attack=FusionRipperAttack(str(p),max_offset_m=None)
            self.assertIsNone(attack.max_offset_m)
            for cap in [0.,.5,float('inf'),float('nan')]:
                with self.assertRaises(ValueError):FusionRipperAttack(str(p),max_offset_m=cap)

if __name__=='__main__':unittest.main()
