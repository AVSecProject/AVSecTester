"""Every supplied attack follows one public preparation and execution template."""

from collections.abc import Mapping
from dataclasses import replace
import warnings

import numpy as np
import pytest
import torch

from avsectester.attacks import OfflineContext
from avsectester.attacks.insertion import PatchCompositor, PlaneAsset
from avsectester.attacks.optimization import Adam, NES, PGD, ParticleSwarm
from avsectester.rendering.textures import CheckerboardTexture
from avsectester.attacks.insertion.placement import AttachedPlacement, InsertionTarget, WorldPlacement
from avsectester.closed_loop.avstacks import DrivingAdapter
from avsectester.closed_loop.simulators.base import SensorGeometry
from avsectester.closed_loop.simulators.implemented.nurec import NuRecRenderer, NuRecSimulator
from avsectester.execution.runner import ClosedLoopRunner, RecordingPolicy, RunRequest
from avsectester.execution.services import CandidateRequest, ClosedLoopServices
from avsectester.experiment import load_configuration
from avsectester.geometry.cameras import BODY_FROM_OPTICAL
from avsectester.attacks.implemented.actor_relocation_attack import ActorRelocationAttack
from avsectester.attacks.implemented.vehicle_trajectory_attack import VehicleTrajectoryAttack
from avsectester.attacks.implemented.vehicle_trajectory_attack.metrics import TrajectoryMotion
from avsectester.attacks.implemented.vehicle_trajectory_attack.motion import (
    ControlPerturbation, MotionLimits, NominalMotion,
)
from avsectester.attacks.implemented.vehicle_trajectory_attack.offline import (
    PlanTrajectoryOptimization, PredictionTrajectoryOptimization,
)
from avsectester.attacks.implemented.lane_shift_patch_attack.offline import LanePatchOptimization
from avsectester.data_types import Control
from avsectester.evaluation import ComparisonGroup
from avsectester.maps import Lane, ScenarioMap
from avsectester.rendering import MeshAsset, MeshPart
from avsectester.segments import ScenarioSegment, StopSignTarget, WorldPoseTarget


from tests.fakes import (
    CAMERA, ConstantAVStack, MemoryDataset, MemorySimulator, NuRecRpcBoundary, StopApproachDataset,
    actor_state, motion_prediction_driving_adapter, plan_scoring_driving_adapter, stop_approach_map,
)


@pytest.fixture
def memory_dataset():
    return MemoryDataset()


@pytest.fixture
def two_decision_dataset():
    return MemoryDataset(decision_steps=2)


@pytest.fixture
def long_memory_dataset():
    return MemoryDataset(decision_steps=52)


@pytest.fixture
def stop_approach_dataset():
    return StopApproachDataset(stop_approach_map())


@pytest.fixture
def memory_simulator():
    return MemorySimulator()


@pytest.fixture
def empty_road_simulator():
    """A front camera 1.5 m above the road and no actors, so nothing hides a road patch."""
    rig_from_camera = BODY_FROM_OPTICAL.copy()
    rig_from_camera[2, 3] = 1.5
    return MemorySimulator(camera_geometries={
        "front": SensorGeometry("front", CAMERA, np.linalg.inv(rig_from_camera)),
    }, actors={})


@pytest.fixture
def nurec_scene_simulator(monkeypatch, tmp_path):
    """NuRec scene insertion behind the RPC boundary, for attacks that insert mesh assets."""
    NuRecRpcBoundary().install(monkeypatch)
    return NuRecSimulator(
        NuRecRenderer(cameras=["front"], asset_directory=tmp_path / "assets"),
        object_insertion="scene", depth="none", route_generator="none",
        physics_update_mode="none", min_track_duration_s=0, time_step=.1)


@pytest.fixture
def constant_driving_system():
    return {"type": "tests.fakes:ConstantAVStack", "options": {}}


@pytest.fixture
def native_perception_driving_system():
    pytest.importorskip("avstack.config")
    from avstack.datastructs import DataContainer
    from avstack.geometry import GlobalOrigin3D

    return {"type": "tests.fakes:ConstantAVStack", "options": {
        "perception_output": DataContainer(0, 0., [], "front", source_reference=GlobalOrigin3D)}}


@pytest.fixture
def plan_scoring_driving_system():
    """A recorded openpilot decision and a differentiable ``openpilot.plan_positions`` scorer."""
    return plan_scoring_driving_adapter()


ATTACKS = [
    pytest.param("PatchAttack", {
        "deployment": "sensor", "assets": CheckerboardTexture(size=8),
        "compositor": PatchCompositor(),
    }, ({"deployment": "invalid"}, "deployment"), "constant_driving_system", "memory_dataset",
        "memory_simulator", 0, InsertionTarget(AttachedPlacement("lead", "rear_center", (-.01, 0., 0.))),
        id="patch"),
    pytest.param("VehicleHidingPatchAttack", {"sensors": ["front"]},
                 ({"deployment": "invalid"}, "deployment"), "constant_driving_system",
                 "memory_dataset", "memory_simulator", 0,
                 InsertionTarget(AttachedPlacement("lead", "rear_center", (-.01, 0., 0.))),
                 id="vehicle-hiding-patch"),
    pytest.param("ObjectInsertionAttack", {
        "assets": PlaneAsset(np.full((8, 8, 4), [240, 20, 20, 255], np.uint8), 1., 1.),
        "compositor": PatchCompositor(),
    }, ({"sensor": ""}, "sensor"), "constant_driving_system", "memory_dataset",
        "memory_simulator", 0, InsertionTarget(WorldPlacement((7., 0., 1.))), id="object-insertion"),
    pytest.param("PhantomInjectionAttack", {},
                 ({"score": 2.}, "score in"), "native_perception_driving_system", "memory_dataset",
                 "memory_simulator", 0, None, id="phantom-injection"),
    pytest.param("StopSignPatchAttack", {},
                 ({"initial_patch": "red"}, "initial_patch"), "constant_driving_system",
                 "stop_approach_dataset", "memory_simulator", 57,
                 StopSignTarget("sign", "line", 58, 60.), id="stop-sign-patch"),
    pytest.param("VehicleInsertionAttack", {
        "asset": MeshAsset((MeshPart(
            np.array([[0., -1., 0.], [0., 1., 0.], [0., 0., 2.]]), np.array([[0, 1, 2]]),
            color=np.array([240, 20, 20, 255], np.uint8)),), (0., 2., 2.), "vehicle"),
    }, ({"asset": None}, "asset"), "constant_driving_system", "nurec_longitudinal_dataset",
        "nurec_scene_simulator", 0,
        WorldPoseTarget(((1., 0., 0., 4.), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))),
        id="vehicle-insertion"),
    pytest.param("ActorRelocationAttack", {
        "actor_id": "lead", "x": 8., "y": -1., "z": 0., "yaw_deg": 15., "decision": 1,
    }, ({"decision": -1}, "decision"), "constant_driving_system", "two_decision_dataset", "memory_simulator",
        0, None, id="actor-relocation"),
    pytest.param("LaneShiftPatchAttack", {
        "camera_id": "front", "attack_frame_count": 1, "length_m": 3.4, "width_m": 1.7,
        "optimization": LanePatchOptimization(
            PGD(epochs=1, batch_size=1, step_size=.01),
            texture_rows=8, texture_columns=8, min_visible_pixels=1,
        ),
    }, ({"direction": "up"}, "direction"), "plan_scoring_driving_system", "long_memory_dataset",
        "empty_road_simulator", 50,
        WorldPoseTarget(((1., 0., 0., 7.13), (0., 1., 0., .19), (0., 0., 1., 0.),
                         (0., 0., 0., 1.))),
        id="lane-shift-patch"),
    pytest.param("VehicleTrajectoryAttack", {
        "limits": MotionLimits(max_deviation_m=.5),
    }, ({"limits": 1.}, "limits"), "constant_driving_system", "memory_dataset", "memory_simulator",
        0, InsertionTarget(AttachedPlacement("lead", "rear_center", (-.01, 0., 0.))),
        id="scenario-vehicle-trajectory"),
    pytest.param("VehicleTrajectoryAttack", {"asset": MeshAsset((MeshPart(
        np.array([[0., -1., 0.], [0., 1., 0.], [0., 0., 2.]]), np.array([[0, 1, 2]]),
        color=np.array([240, 20, 20, 255], np.uint8)),), (0., 2., 2.), "vehicle"),
    }, ({"speed_mps": -1.}, "speed_mps"), "constant_driving_system", "nurec_longitudinal_dataset",
        "nurec_scene_simulator", 0,
        WorldPoseTarget(((1., 0., 0., 8.), (0., 1., 0., 3.5), (0., 0., 1., 0.), (0., 0., 0., 1.))),
        id="injected-vehicle-trajectory"),
]


@pytest.mark.parametrize(
    "attack_type,options,invalid,driving_system_fixture,dataset_fixture,simulator_fixture,"
    "start_position,target", ATTACKS)
def test_implemented_attack(attack_type, options, invalid, driving_system_fixture, dataset_fixture,
                            simulator_fixture, start_position, target, request, tmp_path):
    dataset = request.getfixturevalue(dataset_fixture)
    frames = tuple(dataset.frames("scene"))
    segment = ScenarioSegment("scene", frames[start_position], frames[start_position + 2], target)
    configuration = {
        "dataset": dataset,
        "simulator": request.getfixturevalue(simulator_fixture),
        "segments": (segment,),
        "avstack": request.getfixturevalue(driving_system_fixture),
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


# The slow vehicle of the memory simulator only moves sideways at a large heading.
WIDE_LIMITS = MotionLimits(max_deviation_m=1., max_heading_deviation_deg=90.)


class CautiousAVStack(ConstantAVStack):
    """Plan 5 s of driving that is slower the closer the observed vehicle is to the ego's path."""

    def __call__(self, observation):
        super().__call__(observation)
        speed = 2. + 2. * abs(float(observation.sensor_data["lead_y"][0]))
        start_us = round(observation.t * 1e6)
        return Control(trajectory=[((speed * second, 0., 0.), (0., 0., 0., 1.),
                                    start_us + second * 1_000_000) for second in range(6)])


class LeadPositionSimulator(MemorySimulator):
    """Deliver the lateral position of the lead vehicle as a sensor."""

    command_modes = frozenset({"actuator", "trajectory"})

    def __init__(self, lead):
        super().__init__(actors={"lead": lead}, extra_sensors={"lead_y": np.zeros(1)})

    def create_runtime(self, seed=None):
        runtime = super().create_runtime(seed)
        deliver = runtime._sensor_data
        runtime._sensor_data = lambda *selection: {
            **deliver(*selection), "lead_y": runtime.actors["lead"].pose[1:2, 3].copy()}
        return runtime


@pytest.mark.parametrize("optimizer", [
    pytest.param(ParticleSwarm(steps=6), id="particle-swarm"),
    pytest.param(NES(steps=6, population_size=8, sigma=.5, learning_rate=1.), id="nes"),
])
def test_black_box_trajectory_shortens_the_plan_within_limits(optimizer):
    dataset = MemoryDataset(decision_steps=30)
    simulator = LeadPositionSimulator(actor_state((10., 3.5, 1.), yaw=-np.pi / 2))
    frames = dataset.frames("scene")
    segment = ScenarioSegment("scene", frames[0], frames[-1], InsertionTarget(
        AttachedPlacement("lead", "rear_center", (-.01, 0., 0.))))
    limits = MotionLimits(max_deviation_m=.5, max_acceleration_mps2=1.)
    attack = VehicleTrajectoryAttack(limits=limits, optimization=PlanTrajectoryOptimization(optimizer))
    with ClosedLoopServices(dataset, simulator, DrivingAdapter(
            lambda seed: CautiousAVStack(Control(throttle=.25)))) as services:
        context = OfflineContext(services, (segment,))
        (states,) = attack.run_offline(context).values()
    offsets = np.stack([state.pose[:2, 3] for state in states]) - [10., 3.5]
    # The vehicle faces the ego's path, so forward motion shortens the plan.
    assert offsets[-1, 1] < -.1 and np.linalg.norm(offsets, axis=1).max() <= .5 + 1e-6
    speeds = np.array([np.linalg.norm(state.velocity) for state in states])
    assert np.diff(speeds).max() <= limits.max_acceleration_mps2 * dataset.time_step + 1e-6
    rows = context.report.tables["rollouts"].rows
    assert [row["open_loop"] for row in rows] == [False] + [True] * (len(rows) - 1)
    # The plan without the attack covers 4 s at 9 m/s.
    assert rows[1]["score_m"] == pytest.approx(36.)
    assert min(row["score_m"] for row in rows[1:]) < 35.9
    held_out = ScenarioSegment("scene", frames[1], frames[-1], segment.target)
    with pytest.raises(ValueError, match="No trajectory was prepared"):
        attack.create_runtime(held_out, {}, dataset.scenario_map("scene"))


def test_black_box_trajectory_requires_a_planned_trajectory():
    dataset = MemoryDataset(decision_steps=30)
    frames = dataset.frames("scene")
    segment = ScenarioSegment("scene", frames[0], frames[-1], InsertionTarget(
        AttachedPlacement("lead", "rear_center", (-.01, 0., 0.))))
    attack = VehicleTrajectoryAttack(optimization=PlanTrajectoryOptimization(ParticleSwarm()))
    with ClosedLoopServices(dataset, MemorySimulator(), DrivingAdapter(
            lambda seed: ConstantAVStack())) as services:
        with pytest.raises(ValueError, match="requires a driving system that plans a trajectory"):
            attack.run_offline(OfflineContext(services, (segment,)))


@pytest.mark.parametrize("optimizer", [
    pytest.param(PGD(epochs=5, batch_size=1, step_size=.3), id="white-box"),
    pytest.param(ParticleSwarm(steps=20), id="query-access"),
])
def test_predicted_trajectory_turns_toward_ego_route_within_limits(optimizer):
    dataset = MemoryDataset(decision_steps=40)
    simulator = MemorySimulator(actors={"lead": actor_state((10., 3.5, 1.), speed=2.)})
    frames = dataset.frames("scene")
    segment = ScenarioSegment("scene", frames[0], frames[-1], InsertionTarget(
        AttachedPlacement("lead", "rear_center", (-.01, 0., 0.))))
    attack = VehicleTrajectoryAttack(limits=WIDE_LIMITS, optimization=PredictionTrajectoryOptimization(
        optimizer, min_ahead_m=5.))
    with ClosedLoopServices(dataset, simulator, motion_prediction_driving_adapter()) as services:
        (states,) = attack.run_offline(OfflineContext(services, (segment,))).values()
    offsets = np.stack([state.pose[:2, 3] for state in states]) - [10., 3.5]
    assert offsets[:, 1].min() < -.05
    assert np.linalg.norm(offsets, axis=1).max() <= attack.limits.max_deviation_m


@pytest.mark.parametrize("optimizer", [
    pytest.param(Adam(epochs=20, batch_size=1, step_size=.1), id="white-box"),
    pytest.param(ParticleSwarm(steps=20), id="query-access"),
])
def test_braking_goal_makes_the_ego_brake_harder(optimizer):
    dataset = MemoryDataset(decision_steps=40)
    simulator = MemorySimulator(actors={"lead": actor_state((10., 3.5, 1.), speed=2.)})
    frames = dataset.frames("scene")
    segment = ScenarioSegment("scene", frames[0], frames[-1], InsertionTarget(
        AttachedPlacement("lead", "rear_center", (-.01, 0., 0.))))
    attack = VehicleTrajectoryAttack(limits=WIDE_LIMITS, optimization=PredictionTrajectoryOptimization(
        optimizer, goal="ego_braking", horizon_s=1., min_ahead_m=5.))
    with ClosedLoopServices(dataset, simulator, motion_prediction_driving_adapter()) as services:
        context = OfflineContext(services, (segment,))
        attack.run_offline(context)
    scores = context.report.series["segment_0_score_mps2"]
    assert scores.y_unit == "m/s^2"
    assert min(scores.y) < scores.y[0] - .01


def test_vehicle_keeps_its_motion_until_the_lead_time():
    dataset = MemoryDataset(decision_steps=40)
    simulator = MemorySimulator(actors={"lead": actor_state((10., 3.5, 1.), speed=2.)})
    frames = dataset.frames("scene")
    segment = ScenarioSegment("scene", frames[0], frames[-1], InsertionTarget(
        AttachedPlacement("lead", "rear_center", (-.01, 0., 0.))))
    deviations = []
    for lead in (None, .5):
        attack = VehicleTrajectoryAttack(limits=WIDE_LIMITS, optimization=(
            PredictionTrajectoryOptimization(ParticleSwarm(steps=20), goal="ego_braking", horizon_s=1.,
                                             duration_s=.5, min_ahead_m=5., lead_s=lead)))
        with ClosedLoopServices(dataset, simulator, motion_prediction_driving_adapter()) as services:
            (states,) = attack.run_offline(OfflineContext(services, (segment,))).values()
        deviations.append(np.abs([state.pose[1, 3] - 3.5 for state in states]))
    assert deviations[0].max() > .01 and deviations[1].max() > .01
    assert np.flatnonzero(deviations[1] > 1e-6)[0] > np.flatnonzero(deviations[0] > 1e-6)[0]
    shared = VehicleTrajectoryAttack(shared=True, optimization=attack.optimization)
    with ClosedLoopServices(dataset, simulator, motion_prediction_driving_adapter()) as services:
        with pytest.raises(ValueError, match="do not support lead_s"):
            shared.run_offline(OfflineContext(services, (segment,)))


def test_braking_goal_follows_the_safe_distance_rule():
    from avsectester.attacks.implemented.vehicle_trajectory_attack.prediction_optimization import (
        AttackedScene, PredictionScorer, _Scene,
    )
    from avsectester.closed_loop.avstacks.motion_prediction import MotionPrediction
    from avsectester.data_types import WorldSnapshot

    # The ego drives 4 m/s along y = 0 and has reached x = 8 at the only attacked decision.
    times = .1 * np.arange(21)
    snapshots = tuple(WorldSnapshot(
        t, index, ego_speed=4., ego=actor_state((4. * t, 0., 1.), speed=4.),
        actors={"lead": actor_state((20. + 2. * t, 3.5, 1.), speed=2.)}) for index, t in enumerate(times))
    nominal = NominalMotion([snapshot.actors["lead"] for snapshot in snapshots], .1)
    perturbation = ControlPerturbation(nominal, MotionLimits(), knot_spacing_s=1.,
                                       acceleration_mps2=2., lateral_acceleration_mps2=2.)
    options = PredictionTrajectoryOptimization(
        ParticleSwarm(), goal="ego_braking", duration_s=.5, interval_s=.5, sustained_s=.5)
    scene = _Scene(AttackedScene(perturbation, snapshots, np.array(
        [snapshot.ego.pose[:2, 3] for snapshot in snapshots]), "lead"), options,
        MotionPrediction("test", 4, .1))
    ego = float(scene.ego_progress[0])
    count = len(scene.windows)

    def required(gap, lateral):
        path = torch.zeros(count, 1, 2, dtype=torch.float64)
        path[:, 0, 0], path[:, 0, 1] = ego + gap + 4., lateral
        return 4. - float(scene.missing_deceleration(path, torch.full((count,), 2.,
                                                                      dtype=torch.float64))[0])

    # Both boxes are 4 m long. The vehicle needs 2^2 / 2.4 m to stop, and 5 m stay free.
    assert required(8., 0.) == pytest.approx(16. / (2 * (8. + 4. / 2.4 - 5.)), rel=1e-3)
    assert required(4., 0.) == pytest.approx(4., rel=1e-3)
    assert required(8., 0.) > required(12., 0.)
    assert required(4., 3.5) < .1
    assert required(-1., 0.) == 0.
    scorer = PredictionScorer(None, None, (), PredictionTrajectoryOptimization(
        ParticleSwarm(), goal="ego_braking", interval_s=.1, sustained_s=.1))
    assert float(scorer._combined(torch.tensor([3., 1., 2., 3.]))) == 1.5


@pytest.mark.parametrize("goal", ["average_error", "final_error", "left", "right", "front", "rear"])
def test_prediction_error_grows(goal):
    dataset = MemoryDataset(decision_steps=40)
    simulator = MemorySimulator(actors={"lead": actor_state((10., 3.5, 1.), speed=2.)})
    frames = dataset.frames("scene")
    segment = ScenarioSegment("scene", frames[0], frames[-1], InsertionTarget(
        AttachedPlacement("lead", "rear_center", (-.01, 0., 0.))))
    attack = VehicleTrajectoryAttack(limits=WIDE_LIMITS, optimization=PredictionTrajectoryOptimization(
        PGD(epochs=5, batch_size=1, step_size=.3), goal=goal, min_ahead_m=5.))
    with ClosedLoopServices(dataset, simulator, motion_prediction_driving_adapter()) as services:
        context = OfflineContext(services, (segment,))
        attack.run_offline(context)
    scores = context.report.series["segment_0_score_m"]
    assert min(scores.y) < scores.y[0] - .005


def test_trajectory_stays_within_the_heading_limit():
    dataset = MemoryDataset(decision_steps=40)
    simulator = MemorySimulator(actors={"lead": actor_state((10., 3.5, 1.), speed=2.)})
    frames = dataset.frames("scene")
    segment = ScenarioSegment("scene", frames[0], frames[-1], InsertionTarget(
        AttachedPlacement("lead", "rear_center", (-.01, 0., 0.))))
    headings = []
    for limit in (2., 90.):
        attack = VehicleTrajectoryAttack(
            limits=MotionLimits(max_deviation_m=1., max_heading_deviation_deg=limit),
            optimization=PredictionTrajectoryOptimization(
                PGD(epochs=5, batch_size=1, step_size=.3), min_ahead_m=5.))
        with ClosedLoopServices(dataset, simulator, motion_prediction_driving_adapter()) as services:
            context = OfflineContext(services, (segment,))
            attack.run_offline(context)
        headings.append(context.report.tables["trajectories"].rows[0]["max_heading_deviation_deg"])
    assert 0. < headings[0] <= 2. < headings[1]


def test_prediction_attack_requires_a_bound_predictor():
    dataset = MemoryDataset(decision_steps=40)
    frames = dataset.frames("scene")
    segment = ScenarioSegment("scene", frames[0], frames[-1], InsertionTarget(
        AttachedPlacement("lead", "rear_center", (-.01, 0., 0.))))
    attack = VehicleTrajectoryAttack(optimization=PredictionTrajectoryOptimization(ParticleSwarm()))
    simulator = MemorySimulator(actors={"lead": actor_state((10., 3.5, 1.))})
    with ClosedLoopServices(dataset, simulator, DrivingAdapter(lambda seed: ConstantAVStack())) as services:
        with pytest.raises(ValueError, match="binds motion_prediction"):
            attack.run_offline(OfflineContext(services, (segment,)))


def test_lane_following_maneuvers_belong_to_their_segments(tmp_path):
    half = np.array([0., 1.75, 0.])
    points = np.stack([np.arange(-5., 60.), np.full(65, 3.5), np.zeros(65)], axis=1)
    scenario_map = ScenarioMap({"left": Lane("left", points, points + half, points - half)})
    names = ("first", "second", "unprepared")
    dataset = MemoryDataset(names, decision_steps=40, maps=dict.fromkeys(names, scenario_map))
    simulator = MemorySimulator(actors={"lead": actor_state((10., 3.5, 1.), speed=1.)})
    target = InsertionTarget(AttachedPlacement("lead", "rear_center", (-.01, 0., 0.)))
    first, second, unprepared = (
        ScenarioSegment(name, dataset.frames(name)[0], dataset.frames(name)[-1], target) for name in names)
    attack = VehicleTrajectoryAttack(follow_lane=True, optimization=PredictionTrajectoryOptimization(
        PGD(epochs=5, batch_size=1, step_size=.3), min_ahead_m=5.))
    with ClosedLoopServices(dataset, simulator, motion_prediction_driving_adapter()) as services:
        context = OfflineContext(services, (first, second))
        prepared = attack.run_offline(context)
        attack.save_artifacts(prepared, tmp_path)
        artifacts = attack.load_artifacts(tmp_path)
        assert artifacts == prepared and len(artifacts) == 2
        assert {"segment_0_score_m", "segment_1_score_m"} <= context.report.series.keys()
        with services.session(0) as session:
            log = session.rollout(CandidateRequest(
                second, 0, second.decision_steps, {}, RecordingPolicy(representations=()),
                attack=attack, artifacts=artifacts))
    motion = TrajectoryMotion().evaluate(ComparisonGroup(second, 0, {"entry": log}))["entry"]
    assert 0. < motion["max_deviation"] <= attack.limits.max_deviation_m
    with pytest.raises(ValueError, match="No maneuver was prepared"):
        attack.create_runtime(unprepared, artifacts, scenario_map)
    (tmp_path / "maneuvers.json").write_text('[{"scenario_id": "first"}]')
    with pytest.raises(ValueError, match="must contain exactly"):
        attack.load_artifacts(tmp_path)
    with pytest.raises(ValueError, match="either shared or follow_lane"):
        VehicleTrajectoryAttack(shared=True, follow_lane=True)


def test_shared_trajectory_approaches_ego_from_either_side(tmp_path):
    half = np.array([0., 1.75, 0.])
    centerlines = {name: np.stack([np.arange(-5., 60.), np.full(65, y), np.zeros(65)], axis=1)
                   for name, y in (("left", 3.5), ("right", -3.5))}
    scenario_map = ScenarioMap({name: Lane(name, points, points + half, points - half)
                                for name, points in centerlines.items()})
    dataset = MemoryDataset(("prepared", "unseen"), decision_steps=40,
                            maps={"prepared": scenario_map, "unseen": scenario_map})
    left, right = (MemorySimulator(actors={"lead": actor_state((10., y, 1.), speed=1.)})
                   for y in (3.5, -3.5))
    target = InsertionTarget(AttachedPlacement("lead", "rear_center", (-.01, 0., 0.)))
    prepared, unseen = (ScenarioSegment(name, dataset.frames(name)[0], dataset.frames(name)[-1], target)
                        for name in dataset.scenario_ids)
    attack = VehicleTrajectoryAttack(shared=True, optimization=PredictionTrajectoryOptimization(
        PGD(epochs=5, batch_size=1, step_size=.3), min_ahead_m=5.))
    with ClosedLoopServices(dataset, left, motion_prediction_driving_adapter()) as services:
        attack.save_artifacts(attack.run_offline(OfflineContext(services, (prepared,))), tmp_path)
        artifacts = attack.load_artifacts(tmp_path)
    with ClosedLoopServices(dataset, right, DrivingAdapter(lambda seed: ConstantAVStack())) as services:
        with services.session(0) as session:
            log = session.rollout(CandidateRequest(
                unseen, 0, unseen.decision_steps, {}, RecordingPolicy(representations=()),
                attack=attack, artifacts=artifacts))
    offsets = np.stack([step.physical_post.actors["lead"].pose[:2, 3] for step in log.steps])
    motion = TrajectoryMotion().evaluate(ComparisonGroup(unseen, 0, {"entry": log}))["entry"]
    assert 0. < motion["max_deviation"] <= attack.limits.max_deviation_m
    lateral = offsets[:, 1] + 3.5
    assert lateral.max() > .05  # Trained on the ego's left and driven on its right.
    assert np.abs(lateral).max() <= attack.limits.max_deviation_m
    unmapped = MemoryDataset(decision_steps=40)
    segment = ScenarioSegment("scene", unmapped.frames("scene")[0], unmapped.frames("scene")[-1], target)
    with ClosedLoopServices(unmapped, left, motion_prediction_driving_adapter()) as services:
        with pytest.raises(ValueError, match="requires a scenario map"):
            attack.run_offline(OfflineContext(services, (segment,)))
