"""Every supplied attack follows one public preparation and execution template."""

from collections.abc import Mapping
from dataclasses import replace
import warnings

import numpy as np
import pytest

from avsectester.attacks import OfflineContext
from avsectester.attacks.insertion import PatchCompositor, PlaneAsset
from avsectester.rendering.textures import CheckerboardTexture
from avsectester.attacks.insertion.placement import AttachedPlacement, InsertionTarget, WorldPlacement
from avsectester.closed_loop.simulators.implemented.nurec import NuRecRenderer, NuRecSimulator
from avsectester.execution.runner import ClosedLoopRunner, RecordingPolicy, RunRequest
from avsectester.execution.services import ClosedLoopServices
from avsectester.experiment import load_configuration
from avsectester.attacks.implemented.actor_relocation_attack import ActorRelocationAttack
from avsectester.rendering import MeshAsset, MeshPart
from avsectester.segments import ScenarioSegment, StopSignTarget, WorldPoseTarget


from tests.fakes import (
    MemoryDataset, MemorySimulator, NuRecRpcBoundary, StopApproachDataset, stop_approach_map,
)


@pytest.fixture
def memory_dataset():
    return MemoryDataset()


@pytest.fixture
def two_decision_dataset():
    return MemoryDataset(decision_steps=2)


@pytest.fixture
def stop_approach_dataset():
    return StopApproachDataset(stop_approach_map())


@pytest.fixture
def memory_simulator():
    return MemorySimulator()


@pytest.fixture
def nurec_scene_simulator(monkeypatch, tmp_path):
    """NuRec scene insertion behind the RPC boundary, for attacks that insert mesh assets."""
    NuRecRpcBoundary().install(monkeypatch)
    return NuRecSimulator(
        NuRecRenderer(cameras=["front"], asset_directory=tmp_path / "assets"),
        object_insertion="scene", depth="none", route_generator="none",
        physics_update_mode="none", min_track_duration_s=0, time_step=.1)


@pytest.fixture
def default_driving_options():
    return {}


@pytest.fixture
def native_driving_options():
    pytest.importorskip("avstack.config")
    from avstack.datastructs import DataContainer
    from avstack.geometry import GlobalOrigin3D

    return {"perception_output": DataContainer(0, 0., [], "front", source_reference=GlobalOrigin3D)}


ATTACKS = [
    pytest.param("PatchAttack", {
        "deployment": "sensor", "assets": CheckerboardTexture(size=8),
        "compositor": PatchCompositor(),
    }, ({"deployment": "invalid"}, "deployment"), "default_driving_options", "memory_dataset",
        "memory_simulator", 0, InsertionTarget(AttachedPlacement("lead", "rear_center", (-.01, 0., 0.))),
        id="patch"),
    pytest.param("ObjectInsertionAttack", {
        "assets": PlaneAsset(np.full((8, 8, 4), [240, 20, 20, 255], np.uint8), 1., 1.),
        "compositor": PatchCompositor(),
    }, ({"sensor": ""}, "sensor"), "default_driving_options", "memory_dataset",
        "memory_simulator", 0, InsertionTarget(WorldPlacement((7., 0., 1.))), id="object-insertion"),
    pytest.param("PhantomInjectionAttack", {},
                 ({"score": 2.}, "score in"), "native_driving_options", "memory_dataset", "memory_simulator", 0, None,
                 id="phantom-injection"),
    pytest.param("SpeedFeedbackAttack", {
        "target_speed": 4., "initial_bias": .5,
    }, ({"max_bias": -1.}, "Speed-feedback parameters"), "default_driving_options", "memory_dataset", "memory_simulator", 0, None,
        id="speed-feedback"),
    pytest.param("StopSignPatchAttack", {},
                 ({"initial_patch": "red"}, "initial_patch"), "default_driving_options",
                 "stop_approach_dataset", "memory_simulator", 57,
                 StopSignTarget("sign", "line", 58, 60.), id="stop-sign-patch"),
    pytest.param("VehicleInsertionAttack", {
        "asset": MeshAsset((MeshPart(
            np.array([[0., -1., 0.], [0., 1., 0.], [0., 0., 2.]]), np.array([[0, 1, 2]]),
            color=np.array([240, 20, 20, 255], np.uint8)),), (0., 2., 2.), "vehicle"),
    }, ({"asset": None}, "asset"), "default_driving_options", "nurec_longitudinal_dataset",
        "nurec_scene_simulator", 0,
        WorldPoseTarget(((1., 0., 0., 4.), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))),
        id="vehicle-insertion"),
    pytest.param("ActorRelocationAttack", {
        "actor_id": "lead", "x": 8., "y": -1., "z": 0., "yaw_deg": 15., "decision": 1,
    }, ({"decision": -1}, "decision"), "default_driving_options", "two_decision_dataset", "memory_simulator",
        0, None, id="actor-relocation"),
]


@pytest.mark.parametrize(
    "attack_type,options,invalid,driving_options_fixture,dataset_fixture,simulator_fixture,"
    "start_position,target", ATTACKS)
def test_implemented_attack(attack_type, options, invalid, driving_options_fixture, dataset_fixture,
                            simulator_fixture, start_position, target, request, tmp_path):
    dataset = request.getfixturevalue(dataset_fixture)
    frames = tuple(dataset.frames("scene"))
    segment = ScenarioSegment("scene", frames[start_position], frames[start_position + 2], target)
    configuration = {
        "dataset": dataset,
        "simulator": request.getfixturevalue(simulator_fixture),
        "segments": (segment,),
        "avstack": {"type": "tests.fakes:ConstantAVStack", "options":
                    request.getfixturevalue(driving_options_fixture)},
        "attacks": {"attack": {"type": attack_type, "options": options}},
    }
    configured = load_configuration(configuration)
    attack = configured.attacks["attack"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert replace(configured, attacks={"attack": attack}).describe_configuration()["attacks"]["attack"]["parameters"] is not None
    scenario_map = configured.dataset.scenario_map("scene")
    with ClosedLoopServices(configured.dataset, configured.simulator, configured.avstack) as services:
        assert isinstance(attack.configuration_parameters(), Mapping)
        artifacts = attack.run_offline(OfflineContext(services, (segment,)))
    attack.save_artifacts(artifacts, tmp_path)
    restored = attack.load_artifacts(tmp_path)
    logs = []
    for candidate in (artifacts, restored):
        with configured.simulator.create_runtime(seed=0) as simulator_runtime:
            logs.append(ClosedLoopRunner().run(simulator_runtime, configured.avstack.factory(0), RunRequest(
                segment.decision_steps, start=configured.dataset.scenario_start("scene", segment.start),
                attacks=(attack.create_runtime(segment, candidate, scenario_map),),
                recording=RecordingPolicy(("front",), ("raw", "model_input")),
            )))
    assert all(log.status == "completed" for log in logs)
    actions = [action for row in logs[0].steps for action in row.actions]
    actions.extend(action for event in logs[0].events if event.kind == "initialization"
                   for action in event.data.get("actions", ()))
    assert any(action.get("outcome") == "applied" for action in actions)
    for original, loaded in zip(logs[0].steps, logs[1].steps):
        np.testing.assert_array_equal(loaded.model_observation.sensor_data["front"],
                                      original.model_observation.sensor_data["front"])
        assert loaded.model_observation.ego_speed == original.model_observation.ego_speed
        assert loaded.executed_command == original.executed_command
        np.testing.assert_equal(loaded.actions, original.actions)
    invalid_options, error = invalid
    configuration["attacks"]["attack"]["options"] = {**options, **invalid_options}
    with pytest.raises((ValueError, TypeError), match=error):
        load_configuration(configuration)


def test_relocation_requires_decision_in_segment():
    dataset = MemoryDataset()
    _, start, stop, *_ = dataset.frames("scene")
    segment = ScenarioSegment("scene", start, stop)
    attack = ActorRelocationAttack("lead", 8., 0., 0., 0., decision=1)
    with pytest.raises(ValueError, match="Relocation decision 1 is outside the segment's 1 decisions"):
        attack.create_runtime(segment, None, dataset.scenario_map("scene"))
