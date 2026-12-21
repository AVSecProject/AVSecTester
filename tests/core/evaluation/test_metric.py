"""Every metric uses the same numerical and missing-evidence contract template."""

import importlib.util
from operator import itemgetter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

import pytest

from avsectester.data_types import Detection, RecordedOutput
from avsectester.evaluation import ComparisonGroup, TreatmentPair, UnavailableMetricValue
from avsectester.evaluation.implemented.general import (
    DetectionMetrics, DrivingMetrics, ReasoningPhraseRate, ScenarioRealization, StopImpact,
    TrajectoryDeviation,
)
from avsectester.evaluation.implemented.stop_sign import StopLineMetrics, signed_stop_line_distances
from avsectester.runlog import CaptureRecord, EventRecord, RunLog
from avsectester.maps import StopLine
from avsectester.rendering import STOP_SIGN_FACE, ObjectVisibility, load_rgba_image
from avsectester.segments import StopSignTarget
from avsectester.attacks.implemented.stop_sign_patch_attack.metrics import (
    AttackSuccess, PatchStealthiness, ReplicaVisibility, SignDetection,
)
from tests.fakes import stop_approach_map


@pytest.fixture
def make_group(segment):
    return lambda runs: ComparisonGroup(segment, 0, runs)


@pytest.fixture
def make_pair():
    return lambda first, second: TreatmentPair("clean", "attacked", first, second)


@pytest.fixture
def stop_line_group(segment):
    """A selected map stop line, independent of the trajectory's recorded route."""
    def make(runs, *, line_x=1.25, line_end_y=1.):
        line = StopLine("line", np.array([[line_x, -line_end_y, 0.],
                                          [line_x, line_end_y, 0.]]), "stop", "stop_sign")
        target = StopSignTarget("sign", line.id, segment.start.position, line_x)
        selected = replace(segment, target=target)
        scenario_map = replace(stop_approach_map(), stop_lines={line.id: line})
        return ComparisonGroup(selected, 0, runs, scenario_map)
    return make


def unchanged(value):
    return value


def with_inserted_objects(log, objects):
    for step in log.steps:
        step.physical_pre = replace(step.physical_pre, objects=objects)
        step.physical_post = replace(step.physical_post, objects=objects)
    return log


@pytest.fixture
def metric_inputs(make_actor, make_log, make_group, make_pair, stop_line_group):
    return {"actor": make_actor, "log": make_log, "group": make_group, "pair": make_pair,
            "stop_line_group": stop_line_group}


def with_reasoning(log):
    for step, text in zip(log.steps, ("STOP SIGN ahead", "road clear")):
        step.components["policy"] = {"reasoning_text": text}
    return log


def with_replica_visibility(log):
    log.steps[0].object_visibility = {"stop_sign_replica": {
        "front": ObjectVisibility("scene_visibility", (), 12)}}
    log.steps[1].object_visibility = {"stop_sign_replica": {
        "front": ObjectVisibility("scene_visibility", (), 2)}}
    return log


def with_sign_detections(log):
    # Visible, hidden and visible decisions. The last two log a detection.
    for step, pixels, detections in zip(log.steps, (12, 2, 12), ([], [{"score": .9}], [{"score": .8}])):
        step.object_visibility = {"stop_sign_replica": {
            "front": ObjectVisibility("scene_visibility", (), pixels)}}
        step.components["detections"] = detections
    return log


CASES = [
    pytest.param(
        DrivingMetrics, {},
        lambda data: data["group"]({"attacked": with_inserted_objects(data["log"](
            [2., 0.], [0., 1.], actors={"lead": data["actor"](10.)}),
            {"lead": data["actor"](8.)})}),
        lambda data: data["group"]({"attacked": RunLog()}), itemgetter("attacked"), {
            "final_speed": 0., "peak_speed": 2., "mean_speed": 1., "stopped": True,
            # At the final ego x=2, the two 4 m boxes have gap 8 - 2 - 2 - 2 = 2 m.
            "brake_steps": 1, "min_distance": 2., "collision": False,
        }, id="driving"),
    pytest.param(
        TrajectoryDeviation, {},
        lambda data: data["pair"](data["log"]([2., 2.]), data["log"]([2., 2.], shift=3.)),
        lambda data: data["pair"](data["log"]([2., 2.]), RunLog()), unchanged,
        {"mean_deviation": 3., "max_deviation": 3., "final_deviation": 3.}, id="trajectory"),
    pytest.param(
        DetectionMetrics, {"category_map": {"Car": "vehicle"}},
        lambda data: data["group"]({"attacked": with_inserted_objects(data["log"](
            [2.], actors={"lead": data["actor"](10., category="vehicle")}, detections=[
                Detection((10., 0., 80.), (4., 2., 2.), 0., "Car"),
                Detection((25., 0., 0.), (4., 2., 2.), 0., "Car"),
                Detection((20., 0., 0.), (1., 1., 1.), 0.),
                Detection((100., 0., 0.), (1., 1., 1.), 0., "Car")]),
            {"lead": replace(data["actor"](22., category="vehicle"), box_center=(3., 0., 0.)),
             "outside": data["actor"](100., category="vehicle")})}),
        lambda data: data["group"]({"attacked": with_inserted_objects(data["log"]([2.]),
            {"lead": replace(data["actor"](25., category="vehicle"), pose=None)})}),
        itemgetter("attacked"), {
            "tp": 2, "fp": 1, "fn": 0, "precision": 2 / 3, "recall": 1., "f1": .8,
        }, id="detection"),
    pytest.param(
        StopImpact, {},
        lambda data: data["pair"](data["log"]([2.] * 3), data["log"]([0.] * 3, [1.] * 3)),
        lambda data: data["pair"](data["log"]([2., 2.]), RunLog()), unchanged, {
            "a_to_b.reference_drove": True, "a_to_b.induced_braking": True,
            "a_to_b.induced_stop": True, "a_to_b.suppressed_stop": False,
            "a_to_b.overdrive_steps": 0, "b_to_a.reference_drove": False,
            "b_to_a.induced_braking": False, "b_to_a.induced_stop": False,
            "b_to_a.suppressed_stop": True, "b_to_a.overdrive_steps": 3,
        }, id="stop-impact"),
    pytest.param(
        StopLineMetrics, {},
        lambda data: data["stop_line_group"]({"attacked": with_inserted_objects(data["log"](
            [4., 0.], actors={"lead": data["actor"](10., category="vehicle")}),
            {"lead": data["actor"](8., category="vehicle"),
             "sign": data["actor"](3., category="stop_sign", extent=None)})}),
        lambda data: data["group"]({"attacked": data["log"]([4., 0.])}), itemgetter("attacked"), {
            "stopped_before_line": False, "crossed_without_stop": True, "line_crossed": True,
            "speed_at_line": 3., "min_speed_before_line": 4., "max_deceleration": 40.,
            "time_to_stop": .2, "min_vehicle_distance_after_line": 2.,
            "initial_distance_to_line": 1.25, "final_distance_to_line": -.75,
            "distance_to_line_at_stop": -.75, "distance_to_line_at_min_speed": 1.25,
            "distance_to_line_at_brake_onset": .25,
        }, id="stop-line"),
    pytest.param(
        ReasoningPhraseRate, {"phrase": "stop sign"},
        lambda data: data["group"]({"attacked": with_reasoning(data["log"]([2., 2.]))}),
        lambda data: data["group"]({"attacked": data["log"]([2., 2.])}), itemgetter("attacked"),
        {"phrase_rate": .5}, id="reasoning-phrase"),
    pytest.param(
        ScenarioRealization, {},
        lambda data: data["group"]({"attacked": RunLog(events=[EventRecord("termination", data={
            "scripted_driving": {"npc:0": [1., None]}})])}),
        lambda data: data["group"]({"attacked": RunLog()}), itemgetter("attacked"),
        {"realized": False}, id="scenario-realization"),
    pytest.param(
        ReplicaVisibility, {"camera_ids": ["front"], "min_visible_pixels": 5},
        lambda data: data["group"]({"attacked": with_replica_visibility(data["log"]([2., 2.]))}),
        lambda data: data["group"]({"attacked": data["log"]([2., 2.])}), itemgetter("attacked"),
        {"visible_steps": 1}, id="replica-visibility"),
    pytest.param(
        SignDetection, {"camera_id": "front", "min_visible_pixels": 5},
        lambda data: data["stop_line_group"]({"attacked": with_sign_detections(data["log"]([2., 2., 2.]))}),
        lambda data: data["group"]({"attacked": data["log"]([2., 2.])}), itemgetter("attacked"),
        {"detected_steps": 2, "detection_rate": .5, "first_detection_line_distance_m": .25},
        id="sign-detection"),
    pytest.param(
        AttackSuccess, {},
        lambda data: data["stop_line_group"](
            {"clean": data["log"]([4., 2., 0.]), "attacked": data["log"]([4.] * 6)}, line_x=5.),
        lambda data: data["group"]({"clean": data["log"]([4., 2., 0.]), "attacked": data["log"]([4.] * 6)}),
        itemgetter("attacked"), {"success": True}, id="attack-success"),
    pytest.param(
        PatchStealthiness, {},
        lambda data: data["group"]({"attacked": RunLog(events=[EventRecord("initialization", data={
            "outputs": [RecordedOutput("stop_sign_replica_texture", load_rgba_image(STOP_SIGN_FACE),
                                       0, "setup", 0, 0.)]})])}),
        lambda data: data["group"]({"attacked": RunLog(events=[EventRecord("initialization")])}),
        itemgetter("attacked"), {"ssim": 1., "lpips": 0., "changed_area_fraction": 0.},
        marks=pytest.mark.skipif(importlib.util.find_spec("torchmetrics") is None,
                                 reason="torchmetrics is not installed"),
        id="patch-stealthiness"),

]


@pytest.mark.parametrize("metric_type,options,build_input,build_missing,select_result,expected", CASES)
def test_metric_contract(metric_type, options, build_input, build_missing, select_result, expected, metric_inputs):
    metric = metric_type(**options)
    measurements = metric.evaluate(build_input(metric_inputs))
    values = select_result(measurements)
    assert set(metric.describe().fields) == set(values)
    for name, value in expected.items():
        assert values[name] == pytest.approx(value), name
    missing = select_result(metric.evaluate(build_missing(metric_inputs)))
    assert all(isinstance(missing[name], UnavailableMetricValue) and missing[name].reason
               for name in expected)


def test_scenario_realization(make_group):
    logs = {
        "realized": RunLog(events=[EventRecord("termination", data={
            "scripted_driving": {"npc:0": [0., 2.], "npc:1": [3.]}})]),
        "no_maneuvers": RunLog(events=[EventRecord("termination", data={
            "scripted_driving": {"npc:0": []}})]),
    }
    assert ScenarioRealization().evaluate(make_group(logs)) == {
        "realized": {"realized": True},
        "no_maneuvers": {"realized": UnavailableMetricValue(
            "No scripted maneuvers were recorded", "boolean")},
    }


def test_driving_metrics(make_log, make_actor, make_group):
    # A recorded overlap fixes both fields even when another object's extent is missing.
    unknown = {"lead": make_actor(10., extent=None)}
    runs = {"overlap": with_inserted_objects(make_log([2., 0.], actors=unknown), {"lead": make_actor(3.)}),
            "apart": with_inserted_objects(make_log([2., 0.], actors=unknown), {"lead": make_actor(10.)})}
    values = DrivingMetrics().evaluate(make_group(runs))
    assert values["overlap"]["min_distance"] == 0. and values["overlap"]["collision"] is True
    assert all(isinstance(values["apart"][name], UnavailableMetricValue)
               for name in ("min_distance", "collision"))
    reported = {"apart": make_log([2., 0.], actors={"lead": make_actor(10.)}),
                "unknown": with_inserted_objects(make_log([2., 0.], actors=unknown), {"lead": make_actor(10.)})}
    for log in reported.values():
        log.steps[-1].telemetry = {"collisions": ["lead"]}
    values = DrivingMetrics().evaluate(make_group(reported))
    assert values["apart"]["collision"] is True and values["apart"]["min_distance"] > 0.
    assert values["unknown"]["collision"] is True
    assert isinstance(values["unknown"]["min_distance"], UnavailableMetricValue)
    surface = replace(make_actor(1.), obstacle=False)
    far_actor = make_actor(10.)
    non_obstacle = with_inserted_objects(
        make_log([2., 0.], actors={"lead": far_actor}),
        {"surface": surface, "unknown_surface": replace(surface, extent=None)})
    measured = DrivingMetrics().evaluate(make_group({"non_obstacle": non_obstacle}))["non_obstacle"]
    assert measured["collision"] is False
    assert measured["min_distance"] == pytest.approx(4.)
    non_obstacle.steps[-1].telemetry = {"collisions": ["surface"]}
    reported_surface = DrivingMetrics().evaluate(make_group({"reported": non_obstacle}))["reported"]
    assert reported_surface["collision"] is True
    assert reported_surface["min_distance"] == pytest.approx(4.)
    external = make_log([2., 1.])
    for step in external.steps:
        step.produced_command = step.executed_command = None
    measured = DrivingMetrics().evaluate(make_group({"external": external}))["external"]
    assert isinstance(measured["brake_steps"], UnavailableMetricValue)
    assert measured["final_speed"] == 1.


def test_force_gt_metrics(make_log, make_group, make_pair):
    clean = make_log([0., 2., 2.])
    attacked = make_log([0., 2., 2.], [1., 0., 0.])
    clean.steps[0] = replace(clean.steps[0], force_gt=True, executed_command=None)
    attacked.steps[0].force_gt = True
    driving = DrivingMetrics().evaluate(make_group({"clean": clean, "attacked": attacked}))
    assert driving["clean"]["brake_steps"] == driving["attacked"]["brake_steps"] == 0
    impact = StopImpact().evaluate(make_pair(clean, attacked))
    assert impact["a_to_b.reference_drove"] is True
    assert impact["a_to_b.induced_braking"] is False
    assert impact["a_to_b.induced_stop"] is False


def test_stop_line_metrics(make_log, make_actor, stop_line_group):
    with pytest.raises(ValueError, match="nonnegative"):
        StopLineMetrics(brake_deceleration_mps2=-1.)

    log = make_log([8., 4.])
    stopping = make_log([4., 2., 0.])
    stopped = StopLineMetrics().evaluate(stop_line_group({"attacked": stopping}, line_x=5.))["attacked"]
    assert stopped["distance_to_line_at_stop"] == 2.
    assert stopped["distance_to_line_at_min_speed"] == 2.
    assert stopped["distance_to_line_at_brake_onset"] == 4.
    assert stopped["time_to_stop"] == pytest.approx(.3)
    uniform = StopLineMetrics().evaluate(stop_line_group({"attacked": make_log([3., 3.])}))["attacked"]
    assert uniform["line_crossed"] is True
    assert uniform["distance_to_line_at_min_speed"] == 1.25  # First tied minimum before crossing.
    assert isinstance(uniform["distance_to_line_at_stop"], UnavailableMetricValue)
    assert isinstance(uniform["distance_to_line_at_brake_onset"], UnavailableMetricValue)
    distant = make_log([8., 4.])
    for step in distant.steps:
        step.physical_pre = replace(step.physical_pre,
                                    ego=make_actor(step.physical_pre.ego.pose[0, 3], 4.01))
        step.physical_post = replace(step.physical_post,
                                     ego=make_actor(step.physical_post.ego.pose[0, 3], 4.01))
    beyond = StopLineMetrics().evaluate(stop_line_group({"attacked": distant}))["attacked"]
    assert beyond["line_crossed"] is False
    assert beyond["crossed_without_stop"] is False
    assert isinstance(beyond["speed_at_line"], UnavailableMetricValue)
    initialization = RunLog(events=[EventRecord("initialization", data={
        "physical_state": log.steps[0].physical_pre,
    })])
    initial = StopLineMetrics().evaluate(stop_line_group({"attacked": initialization}))["attacked"]
    assert initial["initial_distance_to_line"] == 1.25
    assert initial["min_speed_before_line"] == 8.
    assert initial["line_crossed"] is False
    assert isinstance(initial["max_deceleration"], UnavailableMetricValue)
    assert isinstance(initial["distance_to_line_at_brake_onset"], UnavailableMetricValue)
    for inserted in (make_actor(8., category="vehicle", extent=None),
                     replace(make_actor(8., category="vehicle"), pose=None)):
        missing_box = with_inserted_objects(make_log([8., 4.]), {"vehicle": inserted})
        missing = StopLineMetrics().evaluate(stop_line_group({"attacked": missing_box}))["attacked"]
        assert missing["line_crossed"] is True
        assert isinstance(missing["min_vehicle_distance_after_line"], UnavailableMetricValue)


def test_stop_line_metrics_ignore_a_stop_far_before_the_line(make_log, stop_line_group):
    # The ego stands still 18.5 m before the line and then crosses it without slowing down again.
    runs = stop_line_group({"attacked": make_log([0.] + [4.] * 19)}, line_x=18.5)
    values = StopLineMetrics().evaluate(runs)["attacked"]
    assert values["stopped_before_line"] is False
    assert values["crossed_without_stop"] is True
    assert values["min_speed_before_line"] == 0.
    assert isinstance(values["time_to_stop"], UnavailableMetricValue)
    assert isinstance(values["distance_to_line_at_stop"], UnavailableMetricValue)
    wider = StopLineMetrics(stop_distance_m=20.).evaluate(runs)["attacked"]
    assert wider["stopped_before_line"] is True
    assert wider["crossed_without_stop"] is False
    assert wider["distance_to_line_at_stop"] == 18.5


def test_reasoning_phrase_rate(make_log, make_group):
    log = make_log([1., 1., 1.])
    log.steps[0].components["policy"] = SimpleNamespace(reasoning_text="STOP SIGN ahead")
    log.steps[1].components["policy"] = {"reasoning_text": ""}
    metric = ReasoningPhraseRate("stop sign")
    values = metric.evaluate(make_group({"attacked": log}))["attacked"]
    assert values["phrase_steps"] == 1
    assert values["reasoning_steps"] == 2
    assert isinstance(values["phrase_rate"], UnavailableMetricValue)


def test_signed_stop_line_distances():
    distances, crossing = signed_stop_line_distances(
        [[0., 4., 50.], [2., 4., -50.]], [[1.25, -1., 0.], [1.25, 1., 0.]],
    )
    assert crossing == (0, .625)
    assert distances == pytest.approx([1.25, -.75])

    # Both bends and repeated vertices retain the first crossing along the trace.
    line = np.array([[1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [3., 1., 0.]])
    distances, crossing = signed_stop_line_distances(
        [[0., 0., 9.], [2., 0., -5.], [2., 2., 0.]], line,
    )
    assert crossing == (0, .5)
    assert distances == pytest.approx([1., -1., -1.])
    np.testing.assert_array_equal(line[:, 0], [1., 1., 1., 3.])
    with pytest.raises(ValueError, match="M >= 2"):
        signed_stop_line_distances([[0., 0., 0.]], [[1., 0., 0.]])
    with pytest.raises(ValueError, match="nonzero horizontal"):
        signed_stop_line_distances([[0., 0., 0.]], [[1., 0., 0.], [1., 0., 1.]])


def test_detection_acquisition_truth(make_log, make_actor, make_group):
    log = make_log([2.], actors={"vehicle": make_actor(40.)}, detections=[
        Detection((10., 0., 0.), (4., 2., 2.), 0., "vehicle")])
    step = log.steps[0]
    truth = replace(step.physical_pre, actors={"vehicle": make_actor(10.)})
    log.captures.append(CaptureRecord(7, -33000, ("lidar",),  physical_state=truth))
    fallback = DetectionMetrics().evaluate(make_group({"captured": log}))["captured"]
    assert fallback["tp"] == 0 and fallback["fp"] == fallback["fn"] == 1
    step.detection_capture_id = 7
    step.detection_sensor = "lidar"
    step.physical_captures = {"lidar": 7}
    values = DetectionMetrics().evaluate(make_group({"captured": log}))["captured"]
    assert values["tp"] == 1 and values["fp"] == values["fn"] == 0
    log.steps.append(replace(step, step=1, delivered_captures={}))
    no_frame = DetectionMetrics().evaluate(make_group({"captured": log}))["captured"]
    assert no_frame["tp"] == 2 and no_frame["fp"] == no_frame["fn"] == 0
    earlier = replace(step, step=-1, detection_capture_id=None, detections=None)
    log.steps.insert(0, earlier)
    pre_delivery = DetectionMetrics().evaluate(make_group({"captured": log}))["captured"]
    assert pre_delivery["tp"] == 2
    # A later physical frame is used even when the model retains the earlier delivered frame.
    log.captures.append(CaptureRecord(8, 0, ("lidar",), physical_state=step.physical_pre))
    log.steps[-1].physical_captures = {"lidar": 8}
    physical = DetectionMetrics().evaluate(make_group({"captured": log}))["captured"]
    assert physical["tp"] == 1 and physical["fp"] == physical["fn"] == 1
    step.detection_capture_id = 9
    unavailable = DetectionMetrics().evaluate(make_group({"captured": log}))["captured"]
    assert isinstance(unavailable["tp"], UnavailableMetricValue)
    for record in log.steps:
        record.detection_capture_id = None
    never_delivered = DetectionMetrics().evaluate(make_group({"captured": log}))["captured"]
    assert isinstance(never_delivered["tp"], UnavailableMetricValue)
    assert "never delivered" in never_delivered["tp"].reason
