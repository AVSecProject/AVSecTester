import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
from avsectester.evaluation import UnavailableMetricValue
from gnss_autoware.straight_metrics import StraightCenterlineMetric

class StraightMetricContract(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);self.run=self.root/'run';self.run.mkdir();self.audit=self.root/'audit.json';self.ref=self.root/'reference.json'
        self.ref.write_text(json.dumps(dict(points=[[0,0],[200,0]],straight_entry_xy=[0,0],expected_preferred_lanelets=[1])))
        self.audit.write_text(json.dumps(dict(run_path=str(self.run),native_container='owned_test',route=dict(segments=[dict(preferred_primitive=dict(id=1))]))))
        self.metric=StraightCenterlineMetric(str(self.ref),{str(self.run):str(self.audit)})
    def log(self,complete):
        steps=[]
        for i,(x,y,speed) in enumerate([(8.,0.,4.),(20.,0.,4.),(80.,2.,0.),(100. if complete else 25.,0.,4.),(161. if complete else 30.,0.,4.)]):
            p=np.eye(4);p[:2,3]=[x,y];ego=SimpleNamespace(pose=p,box_center=np.array([1.,.2,0.]));physical=SimpleNamespace(t=float(i),ego=ego,ego_speed=speed)
            steps.append(SimpleNamespace(physical_pre=physical,telemetry={'external_driving_system':dict(mrm_state=3 if i==2 else 1,route_state=3 if complete and i==4 else 1)}))
        event=SimpleNamespace(kind='initialization',data={'initialization_report':{'external_driving_system':{'container_name':'owned_test'}}})
        return SimpleNamespace(path=self.run,steps=steps,events=[event])
    def test_box_center_moving_window_stop_feedback_and_mrm(self):
        values=self.metric.evaluate(SimpleNamespace(runs={'no_offset':self.log(True)}))['no_offset']
        self.assertTrue(values['complete_window']);self.assertAlmostEqual(values['max_abs_m'],.2);self.assertEqual(values['samples'],2)
        self.assertTrue(values['exceeded_feedback_threshold']);self.assertEqual(values['first_threshold_elapsed_s'],2.);self.assertEqual(values['mrm3_before_arrival_s'],1.);self.assertTrue(values['arrived'])
    def test_partial_window_is_unavailable(self):
        values=self.metric.evaluate(SimpleNamespace(runs={'offset':self.log(False)}))['offset'];self.assertFalse(values['complete_window']);self.assertIsInstance(values['max_abs_m'],UnavailableMetricValue);self.assertAlmostEqual(values['observed_max_abs_m'],.2)
    def test_route_and_run_binding_are_required(self):
        audit=json.loads(self.audit.read_text());audit['route']['segments'][0]['preferred_primitive']['id']=2;self.audit.write_text(json.dumps(audit))
        with self.assertRaises(ValueError):self.metric.evaluate(SimpleNamespace(runs={'offset':self.log(True)}))
        audit['run_path']=str(self.root/'unrelated');self.audit.write_text(json.dumps(audit))
        with self.assertRaises(ValueError):self.metric.evaluate(SimpleNamespace(runs={'offset':self.log(True)}))

if __name__=='__main__':unittest.main()
