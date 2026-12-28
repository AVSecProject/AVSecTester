import unittest
from types import SimpleNamespace
from copy import deepcopy
import numpy as np
from avsectester.data_types import RosMessage
from gnss_autoware.attacks import ConstantGnssOffsetRuntime,ROS_TYPE
from gnss_autoware.route import FixedRoute

def message(seconds,frame='map'):
    ns=round(seconds*1e9)
    return RosMessage(ROS_TYPE,dict(header=dict(stamp=dict(sec=ns//10**9,nanosec=ns%10**9),frame_id=frame),
        pose=dict(pose=dict(position=dict(x=2.,y=3.,z=4.),orientation=dict(x=.1,y=.2,z=.3,w=.9)),
                  covariance=np.arange(36,dtype=float))))

class ConstantContract(unittest.TestCase):
    def setUp(self):
        self.outputs=[]
        self.context=SimpleNamespace(sim_time=50.,physical_state=SimpleNamespace(t=50.,ego=SimpleNamespace(pose=np.eye(4))),
            record_output=lambda name,value:self.outputs.append((name,value)))
        self.runtime=ConstantGnssOffsetRuntime(FixedRoute([[0,0],[10,10]]),1.,100.,15.,1)
        self.runtime.setup(self.context)
        self.action=self.runtime.step(self.context)[0]

    def test_translation_preserves_message_contract(self):
        original=message(150.);before=deepcopy(original.fields)
        result=self.action.apply(original,self.context)
        p=result.fields['pose']['pose']['position'];delta=np.array([p['x']-2,p['y']-3,p['z']-4])
        np.testing.assert_allclose(delta,[-2**-.5,2**-.5,0],atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(delta),1.)
        self.assertEqual(result.fields['header'],before['header'])
        self.assertEqual(result.fields['pose']['pose']['orientation'],before['pose']['pose']['orientation'])
        np.testing.assert_array_equal(result.fields['pose']['covariance'],before['pose']['covariance'])
        self.assertEqual(original.fields['pose']['pose']['position'],before['pose']['pose']['position'])

    def test_source_clock_bounds_and_duplicates(self):
        early=message(149.95);end=message(165.)
        self.assertIs(self.action.apply(early,self.context),early)
        self.assertIs(self.action.apply(end,self.context),end)
        original=message(150.)
        first=self.action.apply(original,self.context);second=self.action.apply(original,self.context)
        self.assertEqual(first.fields['pose']['pose']['position'],second.fields['pose']['pose']['position'])
        self.assertTrue(self.outputs[-1][1]['duplicate'])

    def test_active_non_map_input_rejected(self):
        with self.assertRaises(ValueError):self.action.apply(message(150.,'odom'),self.context)

if __name__=='__main__':unittest.main()
