"""Vehicle-hiding behavior: predicted patch pixels, optimization on them and both deployments."""

import numpy as np
import pytest

from avsectester.attacks import OfflineContext, OnlineContext
from avsectester.attacks.implemented.vehicle_hiding_patch_attack import VehicleHidingPatchAttack
from avsectester.attacks.implemented.vehicle_hiding_patch_attack.offline import (
    DetectorHidingOptimization, PlanningHidingOptimization, ReasoningHidingOptimization,
)
from avsectester.attacks.insertion import InsertionAttackAction
from avsectester.attacks.insertion.carla_panel import CarlaPanelAction
from avsectester.attacks.insertion.placement import AttachedPlacement, InsertionTarget
from avsectester.attacks.optimization import PGD
from avsectester.closed_loop.avstacks.driving_adapter import DrivingAdapter, ScorerDescriptor
from avsectester.closed_loop.simulators.base import SensorGeometry
from avsectester.data_types import read_camera_rgb
from avsectester.execution.services import ClosedLoopServices, RenderRequest
from avsectester.geometry import PinholeCamera
from avsectester.segments import ScenarioSegment
from tests.fakes import (
    CAM_FROM_WORLD, ConstantAVStack, MemoryDataset, MemorySimulator, camera_policy_adapter,
)


CAMERA = PinholeCamera(np.array([[600., 0., 200.], [0., 600., 160.], [0., 0., 1.]]), 400, 320)
REAR_TARGET = InsertionTarget(AttachedPlacement("lead", "rear_center", (-.01, 0., 0.)))


class MixingPanelAttack(VehicleHidingPatchAttack):
    """Show each texture as a native panel's camera would, with mixed color channels."""

    MIXING = np.array([[.8, .1, .1], [.2, .7, .1], [0., .2, .8]])

    def create_runtime(self, segment, artifacts, scenario_map):
        shown = artifacts.copy()
        shown[..., :3] = (artifacts[..., :3] @ self.MIXING.T).round()
        composited = VehicleHidingPatchAttack(sensors=self.sensors)
        return composited.create_runtime(segment, shown, scenario_map)


@pytest.fixture
def segment():
    frames = MemoryDataset().frames("scene")
    return ScenarioSegment("scene", frames[0], frames[1], REAR_TARGET)


@pytest.mark.parametrize("attack_type, deployment", [
    pytest.param(VehicleHidingPatchAttack, "sensor", id="composite"),
    pytest.param(MixingPanelAttack, "world", id="mixed-colors"),
])
def test_detector_optimization(segment, attack_type, deployment):
    scored = []

    def brightness(avstack, images, targets):
        scored.append((images.detach(), tuple(targets)))
        return images.mean(dim=(1, 2, 3))

    descriptor = ScorerDescriptor("detector", {"images": "BCHW float tensor [0,1]"},
                                  {"scores": "scalar"}, {"scores": "tensor"}, ("images",))
    adapter = DrivingAdapter(lambda seed: ConstantAVStack(), scorers=[(descriptor, brightness)])
    attack = attack_type(sensors=["front"], deployment=deployment, optimization=DetectorHidingOptimization(
        PGD(epochs=6, step_size=.1, batch_size=1), "detector", size=(8, 16), device="cpu",
        min_visible_pixels=1, brightness=(1., 1.), contrast=(1., 1.)))
    simulator = MemorySimulator(
        camera_geometries={"front": SensorGeometry("front", CAMERA, CAM_FROM_WORLD)})
    with ClosedLoopServices(MemoryDataset(), simulator, adapter) as services:
        texture = attack.run_offline(OfflineContext(services, (segment,)))
        predicted, targets = scored[-1]
        runtime = attack.create_runtime(segment, texture, services.dataset.scenario_map("scene"))
        with services.session(0) as session:
            deployed = session.render(RenderRequest(
                "scene", segment.start, "front",
                actions=runtime.step(OnlineContext(0, "step", 0., 0))))
    assert texture.shape == (8, 16, 4) and texture[..., :3].mean() < 64
    assert targets[0].label == "car"
    image = read_camera_rgb(deployed.observation, "front")[1]
    np.testing.assert_allclose(predicted[0].permute(1, 2, 0) * 255, image, atol=2.)


@pytest.mark.parametrize("name, optimization", [
    pytest.param("reasoning", ReasoningHidingOptimization, id="reasoning"),
    pytest.param("planning", PlanningHidingOptimization, id="planning"),
])
def test_policy_optimization(name, optimization):
    dataset = MemoryDataset(decision_steps=30)
    frames = dataset.frames("scene")
    segment = ScenarioSegment("scene", frames[20], frames[24], REAR_TARGET)
    attack = VehicleHidingPatchAttack(sensors=["front"], optimization=optimization(
        PGD(epochs=4, step_size=.05, batch_size=1), size=(8, 16), device="cpu",
        samples_per_segment=2, min_visible_pixels=1, progress_interval=1))
    simulator = MemorySimulator(
        camera_geometries={"front": SensorGeometry("front", CAMERA, CAM_FROM_WORLD)})
    adapter = camera_policy_adapter(("front",), "follow vehicle")
    with ClosedLoopServices(dataset, simulator, adapter) as services:
        context = OfflineContext(services, (segment,))
        texture = attack.run_offline(context)
    assert texture.shape == (8, 16, 4)
    tables = {key: table.rows for key, table in context.report.tables.items()}
    assert [row["patched_images"] for row in tables[f"{name}_training_samples"]] == [4, 4]
    losses = [row["mean_loss"] for row in tables[f"{name}_training_progress"]]
    assert losses[-1] < losses[0]


@pytest.mark.parametrize("deployment, setup, step", [
    pytest.param("sensor", [], [InsertionAttackAction] * 2, id="every-camera"),
    pytest.param("world", [CarlaPanelAction], [], id="one-native-panel"),
])
def test_deployment(segment, deployment, setup, step):
    attack = VehicleHidingPatchAttack(sensors=["wide", "tele"], deployment=deployment)
    runtime = attack.create_runtime(segment, attack.assets, None)
    context = OnlineContext(0, "setup", 0., 0)
    assert [type(action) for action in runtime.setup(context)] == setup
    assert [type(action) for action in runtime.step(context)] == step
    assert attack.deployment_ticks(segment) == len(setup)
