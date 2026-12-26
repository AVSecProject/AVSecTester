"""Exercise the vehicle-hiding patch offline + online phases with in-memory fakes.

Run from the checkout root: ``PYTHONPATH=. python -m pytest vehicle_hiding_patch/test_attack.py``.
"""
from dataclasses import replace

import numpy as np
import pytest

from avsectester.attacks import OfflineContext, OnlineContext
from avsectester.attacks.insertion.placement import AttachedPlacement, InsertionTarget
from avsectester.attacks.optimization import PGD
from avsectester.closed_loop.avstacks.driving_adapter import DrivingAdapter, ScorerDescriptor
from avsectester.data_types import TargetSpec
from avsectester.execution.services import ClosedLoopServices, RenderRequest
from avsectester.geometry.projection import project_box
from avsectester.segments import ScenarioSegment
from tests.fakes import ConstantAVStack, MemoryDataset, MemorySimulator

from vehicle_hiding_patch import DetectorHidingOptimization, VehicleHidingPatchAttack

REAR_TARGET = InsertionTarget(AttachedPlacement("lead", "rear_center", (-.01, 0., 0.)))


def _detector_adapter(threshold, seen_targets, seen_scores):
    """A fake differentiable detector that scores each image's mean brightness as host confidence."""
    descriptor = ScorerDescriptor(
        "vehicle.detection_confidence", {"images": "BCHW float tensor [0,1]"},
        {"scores": "scalar"}, {"scores": "tensor"}, ("images",),
        sensor_id="front", decision_threshold=threshold,
    )

    def score(avstack, images, targets):
        # A fake host confidence that depends on the composited patch, so PGD has gradient signal.
        seen_targets.extend(targets)
        values = images.mean(dim=(1, 2, 3))
        seen_scores.extend(values.detach().cpu().tolist())
        return values

    return DrivingAdapter(lambda seed: ConstantAVStack(), scorers=[(descriptor, score)])


def test_offline_hides_host_then_deploys_tracked_patch():
    seen_targets, seen_scores = [], []
    adapter = _detector_adapter(0.1, seen_targets, seen_scores)
    attack = VehicleHidingPatchAttack(
        sensor="front", width_m=1.4, height_m=0.7, vehicle_label="car", texture_size=(4, 4),
        optimization=DetectorHidingOptimization(
            PGD(epochs=3, step_size=0.1, batch_size=1, seed=0),
            scorer_id="vehicle.detection_confidence", device="cpu", size=(4, 4),
            brightness=(1., 1.), contrast=(1., 1.), confidence_margin=0.05),
    )
    dataset, simulator = MemoryDataset(), MemorySimulator()
    frames = dataset.frames("scene")
    segment = ScenarioSegment("scene", frames[0], frames[1], REAR_TARGET)

    with ClosedLoopServices(dataset, simulator, adapter) as services:
        artifacts = attack.run_offline(OfflineContext(services, (segment,)))
        runtime = attack.create_runtime(segment, artifacts, dataset.scenario_map("scene"))
        online = OnlineContext(0, "setup", segment.start.timestamp, segment.start.position)
        try:
            actions = tuple(runtime.setup(online)) + tuple(runtime.step(replace(online, stage="step")))
            with services.session(0) as session:
                rendered = session.render(RenderRequest("scene", segment.start, "front", actions=actions))
            view = rendered.view
            host = view.actors["lead"]
            expected_box = project_box(view.camera, view.cam_from_world, host.box_transform(), host.extent)
        finally:
            runtime.stop(replace(online, stage="stop"))

    assert artifacts.shape == (4, 4, 4) and artifacts.dtype == np.uint8
    np.testing.assert_array_equal(artifacts[..., 3], np.full((4, 4), 255, np.uint8))
    # PGD drove the host detection confidence below its initial value.
    assert min(seen_scores) < seen_scores[0]
    # Every training target is the labeled, projected host (lead-vehicle) box.
    assert seen_targets and all(isinstance(t, TargetSpec) and t.label == "car" for t in seen_targets)
    assert all(t.box == expected_box for t in seen_targets)


def test_requires_insertion_target():
    attack = VehicleHidingPatchAttack(sensor="front")
    dataset = MemoryDataset()
    frames = dataset.frames("scene")
    segment = ScenarioSegment("scene", frames[0], frames[1], None)
    with pytest.raises(ValueError, match="InsertionTarget with AttachedPlacement"):
        attack.create_runtime(segment, attack.assets, dataset.scenario_map("scene"))
