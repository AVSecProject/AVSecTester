"""Patch-only behavior: native mounting and service-backed optimization samples."""

import numpy as np
import pytest
from dataclasses import replace

from avsectester.attacks import OfflineContext, OnlineContext
from avsectester.attacks.insertion.placement import AttachedPlacement, InsertionTarget
from avsectester.attacks.optimization import PGD, NES
from avsectester.attacks.implemented.patch_attack import PatchAttack
from avsectester.attacks.implemented.patch_attack.offline import PatchOptimization
from avsectester.attacks.insertion.carla_panel import (
    CarlaPatchPanel, DEFAULT_PROP_MESH_PATH, DEFAULT_PROP_TEXTURE_WINDOW, MESH_PROP,
)
from avsectester.attacks.insertion import PatchCompositor
from avsectester.data_types import Control
from avsectester.closed_loop.hooks import Hook, HookSet
from avsectester.closed_loop.avstacks.implemented.external import ExternalAVStack
from avsectester.execution.runner import ClosedLoopRunner, RunRequest
from avsectester.closed_loop.avstacks.driving_adapter import DrivingAdapter, ScorerDescriptor
from avsectester.execution.services import ClosedLoopServices, RenderRequest
from avsectester.closed_loop.simulators.implemented.carla import CarlaSimulator
from avsectester.datasets.implemented.carla import CarlaDataset, CarlaRecipe, PrescribedMotion
from avsectester.geometry.projection import project_box
from avsectester.rendering import DiffusionHarmonizer
from avsectester.segments import ScenarioSegment
from tests.fakes import CarlaNativeBoundary, ConstantAVStack, MemoryDataset, MemorySimulator


REAR_TARGET = InsertionTarget(AttachedPlacement("lead", "rear_center", (-.01, 0., 0.)))


@pytest.mark.parametrize(
    "options, expected_prop, expected_attributes, simulate_physics, avstack_type, simulator_options", [
    pytest.param({}, MESH_PROP, {"mesh_path": DEFAULT_PROP_MESH_PATH, "mass": "1"}, False,
                 ConstantAVStack, {}, id="default-mesh"),
    pytest.param({"prop": MESH_PROP, "prop_mesh_path": "/Game/User/Panel.Panel"}, MESH_PROP,
                 {"mesh_path": "/Game/User/Panel.Panel", "mass": "1"}, False,
                 ConstantAVStack, {}, id="custom-mesh"),
    pytest.param({"prop": "static.prop.streetbarrier"}, "static.prop.streetbarrier", {}, True,
                 ConstantAVStack, {}, id="blueprint"),
    pytest.param({}, MESH_PROP, {"mesh_path": DEFAULT_PROP_MESH_PATH, "mass": "1"}, False,
                 ExternalAVStack, {"ego_control": "ros2", "realtime_factor": 1000.},
                 id="external-world-patch"),
])
def test_create_runtime(monkeypatch, options, expected_prop, expected_attributes, simulate_physics,
                        avstack_type, simulator_options):
    CarlaNativeBoundary().install(monkeypatch, None)
    recipe = CarlaRecipe({"client": {"map_name": "Town03"},
        "ego": {"type": "CarlaMobileActor", "spawn": 0, "vehicle": "vehicle.a", "sensors": [],
                "blueprint_attributes": {"role_name": "ego"}},
        "lead": {"gap": 8., "vehicle": "vehicle.b"}}, 2, .1,
        {"ego": PrescribedMotion(constant_control=Control()),
         "lead": PrescribedMotion(constant_control=Control())})
    dataset = CarlaDataset({"scene": recipe})
    frames = dataset.frames("scene")
    attack = PatchAttack(deployment="world", assets=np.full((3, 4, 4), [0, 255, 0, 255], np.uint8),
                        **options)
    assert attack.configuration_parameters()["prop_mesh_path"] == expected_attributes.get("mesh_path")
    artifacts = np.full((3, 4, 4), [255, 0, 0, 255], np.uint8)
    segment = ScenarioSegment("scene", frames[0], frames[2], REAR_TARGET)
    scenario_map = dataset.scenario_map("scene")
    with pytest.raises(ValueError, match="requires an InsertionTarget with AttachedPlacement"):
        attack.create_runtime(replace(segment, target=None), artifacts, scenario_map)
    deployed = []

    def inspect_native_panel(value, context):
        world = context.simulator_runtime.native["world"]
        panels = [actor for actor in world.get_actors() if actor.type_id.startswith("static.prop")]
        assert len(panels) == 1
        panel = panels[0]
        assert panel.is_alive
        assert panel.type_id == expected_prop
        assert panel.attributes == expected_attributes
        assert panel.simulate_physics == simulate_physics
        assert panel.attached_to is context.simulator_runtime.native["actors"]["lead"]
        transform = panel.get_transform()
        np.testing.assert_allclose([transform.location.x, transform.location.y, transform.location.z],
                                   [-1.81, 0., .7])
        assert transform.rotation.pitch == pytest.approx(90.)
        np.testing.assert_array_equal(panel.textures["Diffuse"], artifacts)
        deployed.append(panel)
        return value

    simulator = CarlaSimulator({"rate": 10., "synchronous": True, "seed": 0}, settle_iters=0,
                               **simulator_options)
    with simulator.create_runtime() as runtime:
        log = ClosedLoopRunner().run(runtime, avstack_type(), RunRequest(
            2, start=dataset.scenario_start("scene", frames[0]),
            attacks=(attack.create_runtime(segment, artifacts, scenario_map),),
            hooks=HookSet([Hook("simulator.step.pre", inspect_native_panel)]),
        ))
    assert log.status == "completed"
    assert deployed and all(not panel.is_alive for panel in deployed)
    missing_host = replace(segment, target=InsertionTarget(replace(REAR_TARGET.placement, host="absent")))
    with simulator.create_runtime() as runtime:
        with pytest.raises(ValueError, match="host 'absent'"):
            ClosedLoopRunner().run(runtime, avstack_type(), RunRequest(
                1, start=dataset.scenario_start("scene", frames[0]),
                attacks=(attack.create_runtime(missing_host, artifacts, scenario_map),),
            ))
    harmonized = CarlaSimulator({"rate": 10.}, settle_iters=0, harmonizer=DiffusionHarmonizer())
    with harmonized.create_runtime() as runtime:
        with pytest.raises(ValueError, match="Use deployment: sensor or composite insertion"):
            ClosedLoopRunner().run(runtime, ConstantAVStack(), RunRequest(
                1, start=dataset.scenario_start("scene", frames[0]),
                attacks=(attack.create_runtime(segment, artifacts, scenario_map),),
            ))


def test_carla_patch_panel(monkeypatch, carla_dataset):
    CarlaNativeBoundary().install(monkeypatch, None)
    start = carla_dataset.scenario_start("scene", carla_dataset.frames("scene")[0])
    panel = CarlaPatchPanel((0., 0., 1.), (0., 0., 0.),
                            np.full((3, 4, 4), 255, np.uint8), mesh_path=DEFAULT_PROP_MESH_PATH)
    with CarlaSimulator({"rate": 10.}, settle_iters=0).create_runtime() as runtime:
        runtime.reset(start)
        native = runtime.native
        actors = panel.apply(native["world"], native["actors"]["ego"])
        try:
            assert len(actors) == 1 and actors[0].is_alive
            with pytest.raises(ValueError, match="requires a nonempty mesh_path"):
                replace(panel, mesh_path=None).apply(native["world"], native["actors"]["ego"])
            with pytest.raises(ValueError, match="mesh_path is only supported"):
                replace(panel, prop="static.prop.streetbarrier").apply(
                    native["world"], native["actors"]["ego"])
            with pytest.raises(ValueError, match="mesh_scale is only supported"):
                replace(panel, prop="static.prop.streetbarrier", mesh_path=None, mesh_scale=.6).apply(
                    native["world"], native["actors"]["ego"])
            assert "scale" not in actors[0].attributes
            actors += replace(panel, mesh_scale=.6).apply(native["world"], native["actors"]["ego"])
            assert actors[1].attributes["scale"] == "0.6"
        finally:
            for actor in actors:
                actor.destroy()


def test_panel_texture_window(monkeypatch, carla_dataset):
    """The visible part of the default mesh shows the texture from edge to edge."""
    CarlaNativeBoundary().install(monkeypatch, None)
    texture = np.zeros((2, 2, 4), np.uint8)
    texture[:, 1, 0] = texture[1, :, 1] = texture[..., 3] = 255
    left, top, right, bottom = DEFAULT_PROP_TEXTURE_WINDOW
    panel = CarlaPatchPanel((0., 0., 1.), (0., 0., 0.), texture, mesh_path=DEFAULT_PROP_MESH_PATH,
                            texture_window=DEFAULT_PROP_TEXTURE_WINDOW)
    with CarlaSimulator({"rate": 10.}, settle_iters=0).create_runtime() as runtime:
        runtime.reset(carla_dataset.scenario_start("scene", carla_dataset.frames("scene")[0]))
        world, ego = runtime.native["world"], runtime.native["actors"]["ego"]
        (actor,) = panel.apply(world, ego)
        painted = actor.textures["Diffuse"]
        size = painted.shape[0]
        rows = (int(top * size) + 2, int(bottom * size) - 2)
        columns = (int(left * size) + 2, int(right * size) - 2)
        np.testing.assert_array_equal(painted[np.ix_(rows, columns)], texture)
        actor.destroy()
        with pytest.raises(ValueError, match="texture_window"):
            replace(panel, texture_window=(.5, 0., .5, 1.)).apply(world, ego)


@pytest.mark.parametrize("algorithm", [
    pytest.param(PGD(epochs=2, batch_size=1), id="PGD"),
    pytest.param(NES(steps=2, population_size=4, learning_rate=2000., seed=0), id="NES"),
])
def test_run_offline(algorithm):
    dataset, simulator = MemoryDataset(), MemorySimulator()
    descriptor = ScorerDescriptor("brightness", {"images": "BCHW float tensor [0,1]"},
                                   {"scores": "scalar"}, {"scores": "tensor"}, ("images",))
    received = []
    scores, targets = [], []

    def score(avstack, images, batch_targets):
        received.extend(images.detach().cpu().numpy().copy())
        values = images.mean(dim=(1, 2, 3))
        scores.extend(values.detach().cpu().tolist())
        targets.extend(batch_targets)
        return values

    driver = DrivingAdapter(lambda seed: ConstantAVStack(), scorers=[(descriptor, score)])
    attack = PatchAttack(deployment="sensor",
                        compositor=PatchCompositor(),
                        optimization=PatchOptimization(algorithm, scorer_id="brightness",
                            device="cpu", size=(4, 4), brightness=(1., 1.), contrast=(1., 1.)))
    frames = dataset.frames("scene")
    segment = ScenarioSegment("scene", frames[0], frames[1], REAR_TARGET)
    with ClosedLoopServices(dataset, simulator, driver) as services:
        artifacts = attack.run_offline(OfflineContext(services, (segment,)))
        runtime = attack.create_runtime(segment, artifacts, dataset.scenario_map("scene"))
        online = OnlineContext(0, "setup", segment.start.timestamp, segment.start.position)
        try:
            actions = tuple(runtime.setup(online))
            actions += tuple(runtime.step(replace(online, stage="step")))
            with services.session(0) as session:
                rendered = session.render(RenderRequest(
                    segment.scenario_id, segment.start, "front", actions=actions))
            exported_score = np.asarray(rendered.observation.sensor_data["front"]).mean() / 255
            view = rendered.view
            host = view.actors["lead"]
            expected_box = project_box(
                view.camera, view.cam_from_world, host.box_transform(), host.extent)
        finally:
            runtime.stop(replace(online, stage="stop"))
    assert artifacts.shape == (4, 4, 4) and artifacts.dtype == np.uint8
    assert received and any(np.ptp(image) > 0 for image in received)
    assert exported_score == pytest.approx(scores[-1], abs=2e-5)
    assert scores[-1] < scores[0]
    assert all(target.box is not None for target in targets)
    assert all(target.box == expected_box for target in targets)
    np.testing.assert_array_equal(artifacts[..., 3], np.full((4, 4), 255, np.uint8))


def test_offline_candidate_frames():
    targets = set()

    def score(avstack, images, batch_targets):
        targets.update(value.box for value in batch_targets)
        return images.mean(dim=(1, 2, 3))

    descriptor = ScorerDescriptor(
        "brightness", {"images": "BCHW float tensor [0,1]"}, {"scores": "scalar"},
        {"scores": "tensor"}, ("images",),
    )
    adapter = DrivingAdapter(lambda seed: ConstantAVStack(), scorers=[(descriptor, score)])
    options = PatchOptimization(PGD(epochs=1, batch_size=2), scorer_id="brightness",
                                size=(4, 4), device="cpu")
    attack = PatchAttack(deployment="sensor", compositor=PatchCompositor(),
                        optimization=options)
    dataset = MemoryDataset()
    frames = dataset.frames("scene")[:4]
    segment = ScenarioSegment("scene", frames[0], frames[-1], REAR_TARGET)
    with ClosedLoopServices(dataset, MemorySimulator(), adapter) as services:
        attack.run_offline(OfflineContext(services, (segment,)))
        with services.session(0) as session:
            boxes = []
            for frame in frames:
                view = session.render(RenderRequest("scene", frame, "front")).view
                host = view.actors["lead"]
                boxes.append(project_box(
                    view.camera, view.cam_from_world, host.box_transform(), host.extent))
    assert len(set(boxes)) == 4
    assert targets == set(boxes[:3])
