"""Provided driving systems satisfy one observation-to-command component contract."""
from types import SimpleNamespace

import pytest

from avsectester.closed_loop.avstacks.implemented.alpamayo import AlpamayoAVStack
from avsectester.closed_loop.avstacks.implemented.camera_forward_collision import CameraForwardCollisionAVStack
from avsectester.closed_loop.avstacks.implemented.modular import ModularAVStack
from avsectester.closed_loop.avstacks.implemented.external import ExternalAVStack
from avsectester.closed_loop.avstacks.implemented.openpilot import OpenpilotAVStack
from avsectester.closed_loop.avstacks.implemented.rule_based import RuleBasedAVStack
from avsectester.data_types import Control, Detection
from avsectester.closed_loop.avstacks.driving_adapter import DrivingAdapter


CASES = [
    pytest.param(SimpleNamespace(
        constructor=ExternalAVStack, options={}, fixtures={}, observation="camera_observation",
        prerequisites=(), component_keys=set(), no_components=True, nullable=set(),
        categories=(), no_detections=True, command_modes=frozenset(), command_type=type(None),
    ), id="externally-controlled"),
    pytest.param(SimpleNamespace(
        constructor=ModularAVStack, options={}, fixtures={"pipeline_cfg": "pipeline_config"},
        observation="native_observation",
        prerequisites=("pipeline_config",),
        component_keys=set(), no_components=True, nullable=set(), categories=("Car",),
        no_detections=False, command_modes=frozenset({"actuator"}),
    ), id="modular"),
    pytest.param(SimpleNamespace(
        constructor=AlpamayoAVStack, options={"checkpoint_path": "synthetic-checkpoint",
            "camera_ids": ["front"], "device": "cpu"}, fixtures={}, observation="policy_observation",
        prerequisites=("alpamayo_model_boundary",),
        component_keys={"policy", "command", "route_waypoints", "navigation_command",
            "history_pose_count", "selected_image_times", "selected_capture_ids", "navigation_note",
            "inference_seed", "previous_plan_present"},
        no_components=False, nullable={"route_waypoints"}, categories=(), no_detections=True,
        command_modes=frozenset({"trajectory"}),
    ), id="alpamayo"),
    pytest.param(SimpleNamespace(
        constructor=CameraForwardCollisionAVStack, options={}, fixtures={},
        observation="camera_observation",
        prerequisites=("camera_detector_boundary",),
        component_keys={"perception"}, no_components=False, nullable=set(), categories=(),
        no_detections=True, command_modes=frozenset({"actuator"}),
    ), id="camera-forward-collision"),
    pytest.param(SimpleNamespace(
        constructor=RuleBasedAVStack, options={"camera_id": "front"},
        fixtures={"detector": "rule_based_detector"}, observation="rule_based_observation",
        prerequisites=("rule_based_detector_model",),
        component_keys={"detections", "sign_estimates", "state", "target_track_id",
            "distance_to_stop_m", "acceleration_mps2", "planned_speed_mps", "braking", "tracks",
            "vehicle_detections", "vehicle_estimates", "vehicle_tracks", "skipped_vehicle_detections",
            "lead_track_id", "lead_gap_m", "lead_speed_mps", "lead_lateral_interval_m"},
        no_components=False, nullable={"lead_track_id", "lead_gap_m", "lead_speed_mps",
                                       "lead_lateral_interval_m"},
        categories=(), no_detections=True,
        command_modes=frozenset({"trajectory"}),
    ), id="rule-based"),
    pytest.param(SimpleNamespace(
        constructor=OpenpilotAVStack, options={}, fixtures={"model": "openpilot_model"},
        observation="openpilot_observation", prerequisites=(),
        component_keys={"selected_image_times_us", "feature_history", "decision_index",
            "lane_lines"},
        no_components=False, nullable=set(), categories=(), no_detections=True,
        command_modes=frozenset({"trajectory"}),
    ), id="openpilot"),
]


@pytest.mark.parametrize("case", CASES)
def test_avstack_contract(case, request):
    for prerequisite in case.prerequisites:
        request.getfixturevalue(prerequisite)
    options = {**case.options, **{name: request.getfixturevalue(fixture)
                                 for name, fixture in case.fixtures.items()}}
    observation = request.getfixturevalue(case.observation)()
    adapter = DrivingAdapter(lambda seed: case.constructor(**options))
    avstack = adapter.factory(0)
    try:
        avstack.reset(observation)
        assert isinstance(avstack(observation), getattr(case, "command_type", Control))
        assert avstack.command_modes == case.command_modes
        components = avstack.component_log()
        assert (components is None) == case.no_components
        assert set(components or {}) == case.component_keys
        assert {key for key, value in (components or {}).items() if value is None} == case.nullable
        detections = avstack.detections()
        assert (detections is None) == case.no_detections
        assert tuple(detection.category for detection in detections or ()) == case.categories
        assert all(isinstance(detection, Detection) for detection in detections or ())
    finally:
        avstack.close()
