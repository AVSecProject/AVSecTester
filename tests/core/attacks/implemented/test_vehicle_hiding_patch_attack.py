"""Vehicle-hiding behavior: predicted patch pixels, optimization on them and both deployments."""

import numpy as np
import pytest

from avsectester.attacks import OfflineContext, OnlineContext
from avsectester.attacks.implemented.vehicle_hiding_patch_attack import VehicleHidingPatchAttack
from avsectester.attacks.implemented.vehicle_hiding_patch_attack.metrics import HostCollision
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
from avsectester.evaluation import ComparisonGroup, UnavailableMetricValue
from avsectester.execution.services import ClosedLoopServices, RenderRequest
from avsectester.geometry import PinholeCamera
from avsectester.segments import ScenarioSegment
from tests.fakes import (
    CAM_FROM_WORLD, ConstantAVStack, MemoryDataset, MemorySimulator, actor_state,
    camera_policy_adapter,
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
    attack = attack_type(sensors=["front"], deployment=deployment,
                         prop_mesh_path="/Game/User/Panel.Panel", optimization=DetectorHidingOptimization(
        PGD(epochs=6, step_size=.1, batch_size=1), "detector", size=(8, 16), device="cpu",
        min_visible_pixels=1, brightness=(1., 1.), contrast=(1., 1.),
        patch_shift=0., image_shift_px=0, noise_std=0.))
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


@pytest.mark.parametrize("name, optimization, options", [
    pytest.param("reasoning", ReasoningHidingOptimization, {}, id="reasoning"),
    pytest.param("reasoning", ReasoningHidingOptimization, {"target_text": "continue clear", "margin": 1e4},
                 id="target-text"),
    pytest.param("planning", PlanningHidingOptimization, {}, id="planning"),
])
def test_policy_optimization(name, optimization, options):
    dataset = MemoryDataset(decision_steps=30)
    frames = dataset.frames("scene")
    segment = ScenarioSegment("scene", frames[20], frames[24], REAR_TARGET)
    attack = VehicleHidingPatchAttack(sensors=["front"], optimization=optimization(
        PGD(epochs=4, step_size=.05, batch_size=1), size=(8, 16), device="cpu",
        samples_per_segment=2, min_visible_pixels=1, progress_interval=1, **options))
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
    if options:
        # The fake policy raises the logits of its text with a brighter patch.
        assert texture[..., :3].mean() > 128
        assert len(tables["reasoning_token_margins"]) == 3 * 2 * 2


@pytest.mark.parametrize("deployment, setup, step", [
    pytest.param("sensor", [], [InsertionAttackAction] * 2, id="every-camera"),
    pytest.param("world", [CarlaPanelAction], [], id="one-native-panel"),
])
def test_deployment(segment, deployment, setup, step):
    # 60% of the default panel mesh.
    attack = VehicleHidingPatchAttack(sensors=["wide", "tele"], deployment=deployment,
                                      width_m=.7044, height_m=.8712)
    runtime = attack.create_runtime(segment, attack.assets, None)
    context = OnlineContext(0, "setup", 0., 0)
    actions = runtime.setup(context)
    assert [type(action) for action in actions] == setup
    assert [action.mesh_scale for action in actions] == pytest.approx([.6] * len(setup))
    assert [type(action) for action in runtime.step(context)] == step
    assert attack.deployment_ticks(segment) == len(setup)


def test_native_panel_keeps_its_aspect_ratio():
    with pytest.raises(ValueError, match="aspect ratio"):
        VehicleHidingPatchAttack(sensors=["front"], deployment="world", width_m=1., height_m=.5)
    custom = VehicleHidingPatchAttack(sensors=["front"], deployment="world", width_m=1.,
                                      height_m=.5, prop_mesh_path="/Game/User/Panel.Panel")
    assert custom.prop_mesh_scale == 1.


def test_patch_artifact_holds_only_an_opaque_image(tmp_path):
    attack = VehicleHidingPatchAttack(sensors=["front"])
    texture = np.random.default_rng(0).integers(0, 256, (8, 16, 4), dtype=np.uint8)
    texture[..., 3] = 255
    attack.save_artifacts(texture, tmp_path)
    assert np.array_equal(attack.load_artifacts(tmp_path), texture)
    texture[0, 0, 3] = 0
    attack.save_artifacts(texture, tmp_path)
    with pytest.raises(ValueError, match="must be opaque"):
        attack.load_artifacts(tmp_path)


def test_host_collision_succeeds_only_without_reference_collision(make_log):
    dataset = MemoryDataset()
    frames = dataset.frames("scene")
    segment = ScenarioSegment("scene", frames[0], frames[-1], REAR_TARGET)

    def evaluate(clean, attacked):  # The ego drives forward from the origin.
        runs = {name: make_log([10.] * 6, actors={"lead": actor_state((distance, 0., 0.))})
                for name, distance in (("clean", clean), ("patch", attacked))}
        return HostCollision().evaluate(ComparisonGroup(segment, 0, runs))

    values = evaluate(40., 6.)
    assert values["clean"]["collision"] is False and values["patch"]["collision"] is True
    assert values["patch"]["success"] is True and values["patch"]["time_to_collision"] > 0.
    assert evaluate(6., 6.)["patch"]["success"] is False
    assert isinstance(values["clean"]["time_to_collision"], UnavailableMetricValue)
