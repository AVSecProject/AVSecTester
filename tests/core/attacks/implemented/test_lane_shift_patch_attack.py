"""Lane patch deployment uses the selected pose for each run."""

from dataclasses import replace
from functools import partial

import numpy as np
import pytest
import torch

from avsectester.attacks import OfflineContext, OnlineContext
from avsectester.attacks.insertion import InsertObject
from avsectester.attacks.optimization import PGD
from avsectester.closed_loop.avstacks.base import AVStack
from avsectester.closed_loop.avstacks.driving_adapter import DrivingAdapter, ScorerDescriptor
from avsectester.closed_loop.simulators.base import SensorGeometry
from avsectester.closed_loop.timing import HistoryRequirement
from avsectester.data_types import Control
from avsectester.execution.services import ClosedLoopServices
from avsectester.geometry.cameras import BODY_FROM_OPTICAL
from avsectester.attacks.implemented.lane_shift_patch_attack import LaneShiftPatchAttack
from avsectester.attacks.implemented.lane_shift_patch_attack.offline import LanePatchOptimization
from avsectester.segments import ScenarioSegment, WorldPoseTarget
from tests.fakes import CAMERA, MemoryDataset, MemorySimulator, actor_state


class _AbsoluteTimeDataset(MemoryDataset):
    """Keep source timestamps distinct from the simulator's reset-relative clock."""

    source_start_s = 180834.074994

    def frames(self, scenario_id):
        return tuple(
            replace(frame, timestamp=self.source_start_s + frame.timestamp)
            for frame in super().frames(scenario_id)
        )


class _RecordedDecisionDriver(AVStack):
    """Supply a recorded first decision to the real scorer target builder."""

    history = HistoryRequirement(duration_us=5_000_000, samples=51)
    command_modes = frozenset({"actuator"})

    def reset(self, observation):
        self.components = {}

    def __call__(self, observation):
        latest = max(sample.time_us for sample in observation.delivered("front"))
        self.components = {
            "decision_index": 0,
            "selected_image_times_us": tuple(
                latest - 200_000 * index for index in range(25, -1, -1)
            ),
            "feature_history": np.zeros((24, 512), np.float32),
        }
        return Control()

    def component_log(self):
        return self.components


def _score_plan(calls, _driver, edit_sequences, targets):
    """A small differentiable external model boundary for an offline test."""
    calls.append(tuple(tuple(edits) for edits in edit_sequences))
    paths = []
    for edits, target in zip(edit_sequences, targets):
        lateral = torch.tensor(0.)
        for edit in edits:
            if edit.image_index in target.gradient_image_indices:
                lateral = lateral + (edit.image_chw - edit.baseline_chw).sum() / 100
        zeros = torch.zeros_like(lateral)
        paths.append(torch.stack((zeros, lateral, zeros)).expand(33, 3))
    return torch.stack(paths)


def test_lane_patch_uses_each_segment_target_and_is_not_an_obstacle():
    dataset = MemoryDataset(decision_steps=2)
    frames = dataset.frames("scene")
    attack = LaneShiftPatchAttack(lift_m=.04)
    texture = np.full((4, 5, 4), 128, np.uint8)
    texture[..., 3] = 255
    context = OnlineContext(0, "setup", 0., 0)

    for x in (7., 23.):
        pose = np.eye(4)
        pose[:3, 3] = (x, 2., 0.)
        target = WorldPoseTarget(tuple(tuple(row) for row in pose))
        segment = ScenarioSegment("scene", frames[0], frames[2], target)
        runtime = attack.create_runtime(
            segment, {"texture": texture}, dataset.scenario_map("scene"),
        )
        (action,) = runtime.setup(context)
        assert isinstance(action, InsertObject)
        assert action.obstacle is False
        np.testing.assert_allclose(action.world_from_object[:3, 3], (x, 2., .04))
        np.testing.assert_array_equal(action.asset.surfaces[0].texture, texture)


def test_lane_patch_requires_selected_pose_and_pgd_options():
    dataset = MemoryDataset(decision_steps=1)
    frames = dataset.frames("scene")
    segment = ScenarioSegment("scene", frames[0], frames[1])
    attack = LaneShiftPatchAttack()
    with pytest.raises(TypeError, match="WorldPoseTarget"):
        attack.create_runtime(segment, {"texture": np.zeros((2, 2, 4), np.uint8)}, None).setup(
            OnlineContext(0, "setup", 0., 0),
        )
    with pytest.raises(TypeError, match="LanePatchOptimization"):
        LaneShiftPatchAttack(optimization=object())
    with pytest.raises(TypeError, match="must be PGD"):
        LanePatchOptimization(optimizer=object())
    LaneShiftPatchAttack(optimization=LanePatchOptimization(PGD(epochs=1)))


def _offline_example(actors, *, absolute_time=False):
    calls = []
    dataset = (
        _AbsoluteTimeDataset(decision_steps=53, ego_position=(-_AbsoluteTimeDataset.source_start_s, 0., 0.))
        if absolute_time else MemoryDataset(decision_steps=53)
    )
    rig_from_camera = BODY_FROM_OPTICAL.copy()
    rig_from_camera[2, 3] = 1.5
    simulator = MemorySimulator(camera_geometries={
        "front": SensorGeometry("front", CAMERA, np.linalg.inv(rig_from_camera)),
    }, actors=actors)
    descriptor = ScorerDescriptor(
        "openpilot.plan_positions", {"images": "camera edits"},
        {"positions": "plan positions"}, {"positions": "tensor"},
        differentiable_inputs=("images",), output_shape=(33, 3),
    )
    adapter = DrivingAdapter(
        lambda seed: _RecordedDecisionDriver(),
        scorers=((descriptor, partial(_score_plan, calls)),),
        history=_RecordedDecisionDriver.history,
    )
    frames = dataset.frames("scene")
    segments = []
    for index, x in ((50, 7.13), (51, 7.57)):
        pose = np.eye(4)
        pose[:3, 3] = (x, .19, 0.)
        target = WorldPoseTarget(tuple(tuple(row) for row in pose))
        segments.append(ScenarioSegment("scene", frames[index], frames[53], target))
    attack = LaneShiftPatchAttack(
        camera_id="front", attack_frame_count=1, length_m=3.4, width_m=1.7,
        optimization=LanePatchOptimization(
            PGD(epochs=1, batch_size=1, step_size=.01),
            texture_rows=8, texture_columns=8, min_visible_pixels=1,
        ),
    )
    services = ClosedLoopServices(dataset, simulator, adapter)
    return services, OfflineContext(services, tuple(segments)), attack, calls


def test_lane_patch_optimizes_all_training_segments_through_scoring():
    services, context, attack, calls = _offline_example({})
    with services:
        artifacts = attack.run_offline(context)
    assert artifacts is not None
    assert set(artifacts) == {"texture"}
    training = context.report.tables["lane_patch_training"].rows
    assert {row["decision_frame"] for row in training if row["status"] == "selected"} == {50, 51}
    # The first score is the clean plan, which removes the patch from every visible image.
    sites = context.report.tables["lane_patch_sites"].rows
    (clean_edits,) = calls[0]
    assert len(clean_edits) == sum(
        row["status"] == "matched" and row["decision_frame"] == 50 for row in sites
    )
    assert all(not torch.equal(edit.image_chw, edit.baseline_chw) for edit in clean_edits)
    assert all(row["clean_lateral_m"] != 0 for row in training if row["status"] == "selected")
    assert all(row["uint8_max_difference"] == 0 for row in
               context.report.tables["lane_patch_sites"].rows if row["status"] == "matched")
    gradients = context.report.tables["lane_patch_gradients"].rows
    assert any(row["gradient_enabled"] and row["gradient_norm"] > 0 for row in gradients)
    assert {row["epoch"] for row in context.report.tables["lane_patch_progress"].rows} == {0, 1}


def test_lane_patch_maps_relative_capture_times_to_absolute_dataset_frames():
    services, context, attack, _ = _offline_example({}, absolute_time=True)
    with services:
        assert attack.run_offline(context) is not None
    rows = context.report.tables["lane_patch_sites"].rows
    first_decision = {row["dataset_frame"] for row in rows if row["decision_frame"] == 50}
    assert first_decision == set(range(0, 51, 2))
    assert any(row["status"] == "matched" for row in rows)
    assert all(row["uint8_max_difference"] == 0 for row in rows if row["status"] == "matched")


def test_lane_patch_composites_onto_the_recorded_frame_under_occlusion():
    # A lead vehicle occludes part of the patch. The optimizer composites onto the frame openpilot
    # actually saw (the recorded model input) using the patch's own visibility mask, rather than
    # re-rendering a clean plate, so the occluded pixels are simply not part of the patch footprint
    # and the baseline reconstructs the model input exactly off the patch boundary -- no spurious
    # mismatch -- and optimization proceeds.
    services, context, attack, _ = _offline_example({"lead": actor_state()})
    with services:
        assert attack.run_offline(context) is not None
    rows = context.report.tables["lane_patch_sites"].rows
    assert any(row["status"] == "matched" for row in rows)
    assert all(row["uint8_max_difference"] == 0 for row in rows if row["status"] == "matched")
