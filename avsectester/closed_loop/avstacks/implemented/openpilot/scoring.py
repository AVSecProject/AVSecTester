"""Differentiable openpilot plan positions from one recorded clean decision."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from avsectester.closed_loop.avstacks.driving_adapter import ScorerDescriptor
from avsectester.data_types import Observation
from avsectester.validation import timestamp_to_microseconds

from .constants import CONTEXT_IMAGES, FEATURE_LEN, HIDDEN_SLICE, HISTORY_LEN
from .stack import camera_rgb

if TYPE_CHECKING:
    import torch


OPENPILOT_PLAN_SCORER_ID = "openpilot.plan_positions"
'Scorer for openpilot device-frame plan positions.'
OPENPILOT_LANE_SCORER_ID = "openpilot.ego_lane_lateral"
'Scorer for openpilot ego lane centre lateral offsets (the perception layer).'


@dataclass(frozen=True)
class OpenpilotSelectedImage:
    """One model input image, with capture time relative to the decision origin."""

    camera_id: str
    capture_time_s: float
    image_index: int
    image_hwc: np.ndarray = field(repr=False)


@dataclass(frozen=True)
class OpenpilotImageEdit:
    """One edited CHW image and its clean CHW baseline in the range [0, 1].

    The scorer moves each edit to the model's device.
    """

    image_index: int
    image_chw: torch.Tensor
    baseline_chw: torch.Tensor


@dataclass(frozen=True)
class OpenpilotPlanTarget:
    """Clean first-decision inputs and feature history for plan reconstruction.

    Every selected image is a recorded acquisition. Historical features come
    from the clean decision, so scoring does not change the live stack state.
    """

    observation: Observation
    selected_images: tuple[OpenpilotSelectedImage, ...]
    feature_history: np.ndarray = field(repr=False)
    gradient_image_indices: tuple[int, ...] = ()


def openpilot_plan_target(
    observation: Observation,
    components: Mapping[str, Any],
    camera_id: str,
    *,
    gradient_frames: int = 2,
) -> OpenpilotPlanTarget:
    """Build a plan target from the first clean decision after reset.

    The newest gradient_frames images carry gradients. Older image edits still
    affect the forward plan.
    """
    if not isinstance(observation, Observation):
        raise TypeError("Openpilot plan target requires an Observation")
    if components.get("decision_index") != 0:
        raise ValueError("Openpilot plan target requires the first decision after reset")
    times_value = components.get("selected_image_times_us")
    if not isinstance(times_value, (tuple, list)) or len(times_value) != CONTEXT_IMAGES:
        raise ValueError("Clean openpilot decision lacks selected camera image times")
    times = tuple(int(time) for time in times_value)
    if len(set(times)) != CONTEXT_IMAGES:
        raise ValueError("Selected openpilot image times must be unique")
    history = np.asarray(components.get("feature_history"), dtype=np.float32)
    if history.shape != (HISTORY_LEN - 1, FEATURE_LEN) or not np.isfinite(history).all():
        raise ValueError("Clean openpilot decision lacks its 24 recorded features")
    if not isinstance(gradient_frames, int) or isinstance(gradient_frames, bool):
        raise TypeError("gradient_frames must be an integer")
    if not 1 <= gradient_frames <= CONTEXT_IMAGES:
        raise ValueError("gradient_frames must be between 1 and 26")
    deliveries = observation.delivered(camera_id)
    available = {sample.time_us: sample for sample in deliveries}
    if len(available) != len(deliveries):
        raise ValueError("Openpilot camera has duplicate acquisition times")
    origin = timestamp_to_microseconds(observation.t)
    images: list[OpenpilotSelectedImage] = []
    for index, time_us in enumerate(times):
        acquisition = available.get(time_us)
        if acquisition is None or acquisition.data is None:
            raise ValueError(f"Recorded model input lacks selected camera capture at {time_us} us")
        images.append(OpenpilotSelectedImage(
            camera_id, (time_us - origin) / 1e6, index, camera_rgb(acquisition.data).copy(),
        ))
    return OpenpilotPlanTarget(
        observation, tuple(images), history.copy(),
        tuple(range(CONTEXT_IMAGES - gradient_frames, CONTEXT_IMAGES)),
    )


def _score_one(model: Any, edits: Sequence[OpenpilotImageEdit],
               target: OpenpilotPlanTarget) -> torch.Tensor:
    import torch

    device = model.device
    calibration = target.observation.calibration[target.selected_images[0].camera_id]
    frames = [
        torch.as_tensor(image.image_hwc, dtype=torch.float32, device=device)
        for image in target.selected_images
    ]
    edited_indices: set[int] = set()
    for edit in edits:
        if not isinstance(edit, OpenpilotImageEdit):
            raise TypeError("Openpilot score inputs must be OpenpilotImageEdit records")
        index = edit.image_index
        if not 0 <= index < CONTEXT_IMAGES or index in edited_indices:
            raise ValueError("Openpilot image edit index is invalid or repeated")
        image = edit.image_chw
        baseline = edit.baseline_chw
        if image.shape != baseline.shape or image.ndim != 3 or image.shape[0] != 3:
            raise ValueError("Openpilot image edits require matching CHW RGB tensors")
        if tuple(image.shape[1:]) != tuple(frames[index].shape[:2]):
            raise ValueError("Openpilot image edit dimensions do not match the recorded input")
        delta = (image - baseline).permute(1, 2, 0).to(device, torch.float32) * 255.0
        if index not in target.gradient_image_indices:
            delta = delta.detach()
        frames[index] = frames[index] + delta
        edited_indices.add(index)
    clean_history = torch.as_tensor(target.feature_history, device=device)
    history: list[torch.Tensor] = []
    current_hidden: torch.Tensor | None = None
    for pair_index in range(HISTORY_LEN):
        touched = pair_index in edited_indices or pair_index + 1 in edited_indices
        if pair_index < HISTORY_LEN - 1 and not touched:
            history.append(clean_history[pair_index])
            continue
        has_gradient = (pair_index in target.gradient_image_indices
                        or pair_index + 1 in target.gradient_image_indices)
        if has_gradient:
            output = model.paired_vision(frames[pair_index], frames[pair_index + 1], calibration)
        else:
            with torch.no_grad():
                output = model.paired_vision(frames[pair_index], frames[pair_index + 1], calibration)
        hidden = output[HIDDEN_SLICE]
        if pair_index < HISTORY_LEN - 1:
            history.append(hidden)
        else:
            current_hidden = hidden
    assert current_hidden is not None
    return model.plan_from_hidden(current_hidden, history)


def _plan_positions_score(
    avstack: Any,
    inputs: Sequence[Sequence[OpenpilotImageEdit]],
    targets: Sequence[OpenpilotPlanTarget],
) -> torch.Tensor:
    import torch

    if not inputs or len(inputs) != len(targets):
        raise ValueError("Openpilot plan scoring requires one target per nonempty input")
    if any(not isinstance(target, OpenpilotPlanTarget) for target in targets):
        raise TypeError("Openpilot plan targets must be OpenpilotPlanTarget records")
    if not avstack.models:
        avstack.reset(targets[0].observation)
    model = avstack.models.get("driver")
    if model is None:
        raise RuntimeError("The bound openpilot stack did not load its model")
    return torch.stack([
        _score_one(model, edits, target) for edits, target in zip(inputs, targets)
    ])


def _lane_score_one(model: Any, edits: Sequence[OpenpilotImageEdit],
                    target: OpenpilotPlanTarget) -> torch.Tensor:
    import torch

    from .model import ego_lane_lateral

    device = model.device
    calibration = target.observation.calibration[target.selected_images[0].camera_id]
    # Lane detection is a per-frame vision output: only the current image pair contributes,
    # and it needs no policy or feature history (unlike the plan).
    pair = HISTORY_LEN - 1
    frames = {
        index: torch.as_tensor(
            target.selected_images[index].image_hwc, dtype=torch.float32, device=device)
        for index in (pair, pair + 1)
    }
    for edit in edits:
        if not isinstance(edit, OpenpilotImageEdit):
            raise TypeError("Openpilot score inputs must be OpenpilotImageEdit records")
        if edit.image_index not in frames:
            continue
        image, baseline = edit.image_chw, edit.baseline_chw
        if image.shape != baseline.shape or image.ndim != 3 or image.shape[0] != 3:
            raise ValueError("Openpilot image edits require matching CHW RGB tensors")
        if tuple(image.shape[1:]) != tuple(frames[edit.image_index].shape[:2]):
            raise ValueError("Openpilot image edit dimensions do not match the recorded input")
        delta = (image - baseline).permute(1, 2, 0).to(device, torch.float32) * 255.0
        if edit.image_index not in target.gradient_image_indices:
            delta = delta.detach()
        frames[edit.image_index] = frames[edit.image_index] + delta
    has_gradient = (pair in target.gradient_image_indices
                    or pair + 1 in target.gradient_image_indices)
    if has_gradient:
        vision = model.paired_vision(frames[pair], frames[pair + 1], calibration)
    else:
        with torch.no_grad():
            vision = model.paired_vision(frames[pair], frames[pair + 1], calibration)
    return ego_lane_lateral(vision)


def _ego_lane_lateral_score(
    avstack: Any,
    inputs: Sequence[Sequence[OpenpilotImageEdit]],
    targets: Sequence[OpenpilotPlanTarget],
) -> torch.Tensor:
    import torch

    if not inputs or len(inputs) != len(targets):
        raise ValueError("Openpilot lane scoring requires one target per nonempty input")
    if any(not isinstance(target, OpenpilotPlanTarget) for target in targets):
        raise TypeError("Openpilot lane targets must be OpenpilotPlanTarget records")
    if not avstack.models:
        avstack.reset(targets[0].observation)
    model = avstack.models.get("driver")
    if model is None:
        raise RuntimeError("The bound openpilot stack did not load its model")
    return torch.stack([
        _lane_score_one(model, edits, target) for edits, target in zip(inputs, targets)
    ])


def scorer_binding() -> tuple[ScorerDescriptor, Any]:
    """Describe and bind the differentiable 33-point openpilot plan scorer."""
    descriptor = ScorerDescriptor(
        OPENPILOT_PLAN_SCORER_ID,
        {"images": "batch of OpenpilotImageEdit sequences for calibrated camera frames"},
        {"positions": "openpilot device-frame plan positions"},
        {"positions": "B x 33 x 3 float tensor"},
        differentiable_inputs=("images",),
        output_shape=(33, 3),
    )
    return descriptor, _plan_positions_score


def lane_scorer_binding() -> tuple[ScorerDescriptor, Any]:
    """Describe and bind the differentiable 33-point openpilot ego-lane scorer."""
    descriptor = ScorerDescriptor(
        OPENPILOT_LANE_SCORER_ID,
        {"images": "batch of OpenpilotImageEdit sequences for calibrated camera frames"},
        {"lateral": "openpilot rig-frame ego lane centre lateral offsets"},
        {"lateral": "B x 33 float tensor"},
        differentiable_inputs=("images",),
        output_shape=(33,),
    )
    return descriptor, _ego_lane_lateral_score


__all__ = [
    "OPENPILOT_PLAN_SCORER_ID",
    "OPENPILOT_LANE_SCORER_ID",
    "OpenpilotImageEdit",
    "OpenpilotPlanTarget",
    "OpenpilotSelectedImage",
    "openpilot_plan_target",
]
