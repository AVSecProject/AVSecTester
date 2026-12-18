"""Teacher-forced Alpamayo reasoning logits for white-box image attacks.

``alpamayo_driving_adapter`` binds this scorer as ``alpamayo.reasoning_logits``. A target record
holds one recorded clean decision and its fixed reasoning text. The scorer rebuilds that
decision's driver input, replaces the selected camera images with differentiable edits and
returns the logits aligned with the reasoning text. Choosing scored tokens and the objective is
left to the caller. The scorer is coupled to AlpaSim driver
affc2eab209fa43bdfa2f26c0f8d437922d78a68.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from avsectester.closed_loop.avstacks import driving_adapter
from avsectester.closed_loop.avstacks.implemented.alpamayo import AlpamayoAVStack
from avsectester.data_types import Observation
from avsectester.validation import (
    require_nonnegative_integer, require_positive_integer, timestamp_to_microseconds,
)

_PINNED_CAMERA_INDEX = {
    "camera_cross_left_120fov": 0,
    "camera_front_wide_120fov": 1,
    "camera_cross_right_120fov": 2,
    "camera_front_tele_30fov": 3,
}

ALPAMAYO_REASONING_SCORER_ID = "alpamayo.reasoning_logits"
'Scorer bound to teacher-forced Alpamayo rationale logits.'


@dataclass(frozen=True)
class AlpamayoSelectedImage:
    """One selected camera image, on the local decision clock, in model input order."""

    camera_id: str
    capture_time_s: float
    image_index: int
    image_hwc: Any = field(repr=False)


@dataclass(frozen=True)
class AlpamayoImageEdit:
    """One differentiable CHW image and the clean composite at the same input index."""

    image_index: int
    image_chw: Any
    baseline_chw: Any


@dataclass(frozen=True)
class AlpamayoReasoningTarget:
    """Fixed clean decision conditions for one teacher-forced rationale.

    The selected images identify the exact camera and history slots used by
    the recorded decision. The scorer reconstructs the model input from the
    observation and policy record on every call, without retaining global state.
    """

    observation: Observation
    policy_record: Mapping[str, Any]
    rationale_text: str
    camera_ids: tuple[str, ...]
    inference_seed: int
    selected_images: tuple[AlpamayoSelectedImage, ...]


@dataclass(frozen=True)
class AlpamayoReasoningMetadata:
    """The local checkpoint's text tokenizer and masked trajectory-token range."""

    tokenizer: Any = field(repr=False)
    traj_token_start_idx: int
    traj_vocab_size: int


def _policy_fields_from_record(components: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a recorded native prediction without requesting another inference."""
    prediction = components.get("policy")
    if isinstance(prediction, Mapping):
        fields = dict(prediction)
    else:
        from alpasim_driver.models.base import ModelPrediction

        if not isinstance(prediction, ModelPrediction):
            raise ValueError("Clean decision did not record an Alpamayo policy output")
        fields = {
            name: getattr(prediction, name)
            for name in ("candidate_positions", "selected_index", "reasoning_text")
        }
    return {**components, "policy": fields}


def _selected_image_rgb(image: Any, camera: str):
    import numpy as np

    if hasattr(image, "detach") and hasattr(image, "cpu"):
        pixels = image.detach().cpu().numpy()
    elif isinstance(image, np.ndarray):
        pixels = image
    else:
        rgb = getattr(image, "rgb_image", None)
        if rgb is None:
            raise TypeError(f"Selected Alpamayo input image has no RGB pixels for {camera}")
        return _selected_image_rgb(rgb, camera)
    if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint8:
        raise ValueError(f"Selected Alpamayo image must be HWC uint8 RGB for {camera}")
    return pixels.copy()


def alpamayo_reasoning_target(
    observation: Observation,
    components: Mapping[str, Any],
    camera_ids: Sequence[str],
) -> AlpamayoReasoningTarget:
    """Build a scorer-defined target from a first clean decision after reset.

    ``capture_time_s`` is relative to the decision origin. The matching image
    and its model-input index come from that decision's selected captures.
    A later decision with a previous plan cannot be reconstructed by this scorer.
    The recorded pose history must lie within this observation's estimates.
    The ordering follows AlpaSim driver affc2eab209fa43bdfa2f26c0f8d437922d78a68.
    """
    if not isinstance(observation, Observation):
        raise TypeError("Alpamayo reasoning requires a recorded model observation")
    if not isinstance(components, Mapping):
        raise TypeError("Alpamayo reasoning requires recorded policy components")
    cameras = tuple(camera_ids)
    if not cameras or len(set(cameras)) != len(cameras):
        raise ValueError("Alpamayo reasoning camera_ids must be nonempty and unique")
    if set(cameras) - _PINNED_CAMERA_INDEX.keys():
        raise ValueError("A configured camera is unknown to the Alpamayo driver")
    policy = _policy_fields_from_record(components)
    previous_plan_present = policy.get("previous_plan_present")
    if not isinstance(previous_plan_present, bool):
        raise ValueError("Clean policy record lacks previous-plan presence evidence")
    if previous_plan_present:
        raise ValueError("Alpamayo reasoning requires a first decision without a previous plan")
    recorded_seed = policy.get("inference_seed")
    require_nonnegative_integer(recorded_seed, "recorded inference_seed")
    pose_count = policy.get("history_pose_count")
    require_positive_integer(pose_count, "recorded history_pose_count")
    if pose_count > len(observation.estimated_states()):
        raise ValueError("Recorded pose history extends beyond this observation's estimates")
    rationale = policy["policy"].get("reasoning_text")
    if not isinstance(rationale, str) or not rationale:
        raise ValueError("Clean Alpamayo decision has no reasoning text")
    selected = policy.get("selected_image_times")
    if not isinstance(selected, Mapping):
        raise ValueError("Clean policy record lacks selected camera image times")
    lengths = {len(selected.get(camera, ())) for camera in cameras}
    if len(lengths) != 1 or not lengths or 0 in lengths:
        raise ValueError("Selected camera histories must have the same nonzero length")
    context_length = lengths.pop()
    order = tuple(sorted(cameras, key=_PINNED_CAMERA_INDEX.__getitem__))
    images: list[AlpamayoSelectedImage] = []
    for camera_rank, camera in enumerate(order):
        available = {sample.time_us: sample for sample in observation.delivered(camera)}
        if len(available) != len(observation.delivered(camera)):
            raise ValueError(f"Alpamayo camera {camera!r} has duplicate capture times")
        for history_index, time in enumerate(selected[camera]):
            capture_us = timestamp_to_microseconds(float(time))
            acquisition = available.get(capture_us)
            if acquisition is None or acquisition.data is None:
                raise ValueError(f"Recorded model input lacks selected capture {camera} at {time}")
            images.append(AlpamayoSelectedImage(
                camera, float(time) - observation.t,
                camera_rank * context_length + history_index,
                _selected_image_rgb(acquisition.data, camera),
            ))
    return AlpamayoReasoningTarget(
        observation, policy, rationale, cameras, recorded_seed, tuple(images),
    )


def alpamayo_reasoning_metadata(
    adapter: driving_adapter.DrivingAdapter,
) -> AlpamayoReasoningMetadata:
    """Read tokenizer and masked trajectory-token range from the local checkpoint.

    This loads tokenizer files only, not the Alpamayo weights. The tokenizer
    path and token range come from the same checkpoint used by the bound stack.
    Network downloads are never attempted.
    """
    from transformers import AutoTokenizer

    options = getattr(adapter.factory, "avstack_options", {})
    checkpoint = options.get("checkpoint_path") or os.environ.get("AVSECTESTER_ALPAMAYO_CHECKPOINT")
    if not checkpoint:
        raise ValueError("Alpamayo reasoning requires a local checkpoint_path")
    path = Path(checkpoint)
    configuration = json.loads((path / "config.json").read_text())
    vlm = configuration.get("vlm_name_or_path")
    if not isinstance(vlm, str) or not vlm:
        raise ValueError("Alpamayo checkpoint lacks a VLM tokenizer path")
    tokenizer_path = Path(vlm)
    if not tokenizer_path.is_absolute():
        tokenizer_path = path / tokenizer_path
    if not tokenizer_path.is_dir():
        raise ValueError(f"Alpamayo tokenizer path is unavailable: {tokenizer_path}")
    start = configuration.get("traj_token_start_idx")
    size = configuration.get("traj_vocab_size")
    if (isinstance(start, bool) or not isinstance(start, int) or start < 0
            or isinstance(size, bool) or not isinstance(size, int) or size < 0):
        raise ValueError("Alpamayo checkpoint has an invalid trajectory-token range")
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, local_files_only=True, use_fast=True,
    )
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("Alpamayo reasoning requires a fast local tokenizer")
    return AlpamayoReasoningMetadata(tokenizer, start, size)


def _prediction_input_from_record(target: AlpamayoReasoningTarget):
    """Rebuild the recorded decision's driver input with the stack's own input builder."""
    observation = target.observation
    selected = target.policy_record["selected_image_times"]
    images = {}
    for camera in target.camera_ids:
        available = {sample.time_us: sample for sample in observation.delivered(camera)}
        acquisitions = []
        for time in selected[camera]:
            acquisition = available.get(timestamp_to_microseconds(float(time)))
            if acquisition is None or acquisition.data is None:
                raise ValueError(f"Recorded model input lacks selected capture {camera} at {time}")
            acquisitions.append(acquisition)
        images[camera] = acquisitions
    # The first decision after reset keeps the newest estimates of its own observation.
    estimates = observation.estimated_states()[-target.policy_record["history_pose_count"]:]
    return AlpamayoAVStack._model_input(
        observation, images, estimates,
        inference_seed=target.inference_seed, previous_plan=None,
    )


@dataclass(frozen=True)
class _ReasoningConditions:
    tokenized_data: dict[str, Any]
    ego_history_xyz: Any
    ego_history_rot: Any
    rationale_ids: Any


def _aligned_attention_mask(mask):
    """Preserve causal entries with an SDPA-compatible query-row stride."""
    if mask.stride(-2) % 4 == 0:
        return mask
    key_length = mask.shape[-1]
    padded_length = (key_length + 3) // 4 * 4
    padded = mask.new_empty((*mask.shape[:-1], padded_length))
    padded[..., :key_length] = mask
    return padded[..., :key_length]


class _DifferentiableReasoningForward:
    """Teacher-force the pinned AlpaSim VLM after differentiable multi-frame edits.

    This depends on AlpaSim driver affc2eab209fa43bdfa2f26c0f8d437922d78a68
    for its wrapper, prompt, processor, camera ordering and VLM internals.
    """

    def __init__(self, wrapper: Any, *, offload_activations: bool = True) -> None:
        self.wrapper = wrapper
        self.model = wrapper._model
        self.offload_activations = offload_activations
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def prepare(self, prediction_input: Any, rationale_text: str) -> _ReasoningConditions:
        import torch
        from alpasim_driver.models.alpamayo_base import (
            CAMERA_NAME_TO_INDEX, build_ego_history, route_in_rig_at_t0,
        )
        from alpasim_driver.models.nav_text import route_to_nav_text

        cameras = tuple(sorted(self.wrapper.camera_ids, key=CAMERA_NAME_TO_INDEX.__getitem__))
        pinned = tuple(sorted(self.wrapper.camera_ids, key=_PINNED_CAMERA_INDEX.__getitem__))
        if cameras != pinned:
            raise RuntimeError("Pinned Alpamayo camera order differs from the installed driver")
        images = prediction_input.camera_images
        latest_us = max(timestamp for frames in images.values() for timestamp, _ in frames)
        history_xyz, history_rot, pose_t0 = build_ego_history(
            prediction_input.ego_pose_history,
            latest_us,
            self.wrapper.NUM_HISTORY_STEPS,
            self.wrapper.HISTORY_TIME_STEP,
        )
        route = prediction_input.route
        nav_text = (
            route_to_nav_text(route_in_rig_at_t0(route, prediction_input.ego_pose_history, pose_t0))
            if route is not None else None
        )
        image_frames = self.wrapper._preprocess_images(images)
        messages = self.wrapper._create_chat_message(image_frames, nav_text)
        tokenized = self.wrapper._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            continue_final_message=True,
            return_dict=True,
            return_tensors="pt",
        )
        device = self.wrapper._device
        tokenized_data = {key: value.to(device) for key, value in tokenized.items()}
        tokenizer = self.model.tokenizer
        rationale_ids = torch.tensor(
            tokenizer(rationale_text, add_special_tokens=False).input_ids + [
                tokenizer.convert_tokens_to_ids("<|cot_end|>"),
                tokenizer.convert_tokens_to_ids("<|traj_future_start|>"),
            ],
            dtype=torch.long,
            device=device,
        )[None]
        return _ReasoningConditions(
            tokenized_data,
            history_xyz.to(device),
            history_rot.to(device),
            rationale_ids,
        )

    def logits(self, edits: Sequence[AlpamayoImageEdit], conditions: _ReasoningConditions):
        """Return row-aligned logits for the fixed rationale and its two trailing tokens."""
        return self._with_offload(
            lambda: self._logits_from_pixels(self._edited_pixels(edits, conditions), conditions),
            conditions,
        )

    def _with_offload(self, operation: Callable[[], Any], conditions: _ReasoningConditions):
        import torch

        device = conditions.tokenized_data["input_ids"].device
        if self.offload_activations and device.type == "cuda" and torch.is_grad_enabled():
            def pack(tensor):
                if tensor.is_cuda and tensor.requires_grad:
                    return tensor.device, tensor.to("cpu")
                return tensor

            def unpack(packed):
                if isinstance(packed, tuple):
                    original_device, tensor = packed
                    return tensor.to(original_device)
                return packed

            with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
                return operation()
        return operation()

    def _logits_from_pixels(self, pixels, conditions: _ReasoningConditions):
        import torch
        from transformers.masking_utils import sdpa_mask

        tokenized = conditions.tokenized_data
        if pixels.shape != tokenized["pixel_values"].shape:
            raise ValueError("Edited visual tokens must match the Alpamayo processor output")
        device = tokenized["input_ids"].device
        ids = self.model.fuse_traj_tokens(
            tokenized["input_ids"],
            {
                "ego_history_xyz": conditions.ego_history_xyz.to(device),
                "ego_history_rot": conditions.ego_history_rot.to(device),
            },
        )
        ids = torch.cat((ids, conditions.rationale_ids), dim=1)
        attention = torch.cat(
            (tokenized["attention_mask"], torch.ones_like(conditions.rationale_ids)), dim=1,
        )
        length = ids.shape[1]
        mask = sdpa_mask(
            batch_size=ids.shape[0],
            cache_position=torch.arange(length, device=device),
            kv_length=length,
            attention_mask=attention.to(torch.bool),
            allow_is_causal_skip=False,
        )
        if mask is None:
            raise RuntimeError("The Alpamayo VLM did not produce a causal mask")
        mask = _aligned_attention_mask(mask.to(torch.bool))
        rationale_length = conditions.rationale_ids.shape[1]
        prompt_length = length - rationale_length
        if prompt_length < 1 or rationale_length < 1:
            raise ValueError("The Alpamayo prompt and rationale must contain tokens")
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            output = self.model.vlm(
                input_ids=ids,
                attention_mask=mask,
                image_grid_thw=tokenized["image_grid_thw"],
                pixel_values=pixels,
                use_cache=False,
                logits_to_keep=0,
            )
        # The preceding autoregressive row predicts the next rationale token.
        logits = output.logits[:, prompt_length - 1:-1]
        if logits.shape[1] != rationale_length:
            raise RuntimeError("The Alpamayo VLM did not return all rationale logits")
        return logits

    def _edited_pixels(self, edits: Sequence[AlpamayoImageEdit], conditions: _ReasoningConditions):
        import torch

        if not edits:
            raise ValueError("At least one edited Alpamayo image is required")
        tokenized = conditions.tokenized_data
        original = tokenized["pixel_values"]
        grid = tokenized["image_grid_thw"]
        row_counts = [int(count) for count in grid.prod(dim=1).tolist()]
        if original.shape[0] != sum(row_counts):
            raise ValueError("Alpamayo image grids and visual token rows disagree")
        offsets = [0]
        for count in row_counts:
            offsets.append(offsets[-1] + count)
        pieces = []
        cursor = 0
        previous = -1
        for edit in sorted(edits, key=lambda item: item.image_index):
            if not isinstance(edit, AlpamayoImageEdit):
                raise TypeError("Alpamayo image edits must be AlpamayoImageEdit records")
            index = edit.image_index
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(row_counts):
                raise ValueError("Edited image_index is outside the configured camera history")
            if index == previous:
                raise ValueError(f"Multiple edits address Alpamayo visual frame {index}")
            previous = index
            image = edit.image_chw
            baseline = edit.baseline_chw
            if (not isinstance(image, torch.Tensor) or not isinstance(baseline, torch.Tensor)
                    or image.ndim != 3 or image.shape[0] != 3 or image.shape != baseline.shape):
                raise ValueError("Edited and baseline images must be matching CHW RGB tensors")
            edited_patches = self._patches(image[None], grid[index])
            baseline_patches = self._patches(baseline.detach()[None], grid[index])
            start, end = offsets[index], offsets[index + 1]
            if edited_patches.shape != original[start:end].shape:
                raise ValueError(f"Edited visual-token rows disagree at frame {index}")
            delta = (edited_patches - baseline_patches).to(
                device=original.device, dtype=original.dtype,
            )
            pieces.extend((original[cursor:start], original[start:end] + delta))
            cursor = end
        pieces.append(original[cursor:])
        return torch.cat(pieces, dim=0)

    def _patches(self, image, grid):
        import torch
        import torch.nn.functional as functional

        processor = self.wrapper._processor.image_processor
        grid_t, grid_h, grid_w = (int(value) for value in grid.tolist())
        patch = processor.patch_size
        temporal = processor.temporal_patch_size
        merge = processor.merge_size
        if grid_t != 1 or grid_h % merge or grid_w % merge:
            raise ValueError("Unsupported Alpamayo image grid")
        height, width = grid_h * patch, grid_w * patch
        resize_input = image.float()
        if image.is_cuda and torch.are_deterministic_algorithms_enabled():
            resize_input = resize_input.to("cpu")
        resized = functional.interpolate(
            resize_input, size=(height, width), mode="bicubic",
            align_corners=False, antialias=True,
        ).to(image.device)
        mean = torch.as_tensor(processor.image_mean, device=image.device)[None, :, None, None]
        std = torch.as_tensor(processor.image_std, device=image.device)[None, :, None, None]
        normalized = (resized - mean) / std
        chunks = normalized[0].unsqueeze(0).expand(temporal, -1, -1, -1)
        chunks = chunks.reshape(
            grid_t, temporal, 3, grid_h // merge, merge, patch, grid_w // merge, merge, patch,
        )
        chunks = chunks.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        return chunks.reshape(grid_t * grid_h * grid_w, 3 * temporal * patch * patch)


def _reasoning_logits_score(avstack, inputs, targets):
    """Return differentiable aligned logits without choosing a reasoning objective."""
    import torch
    import torch.nn.functional as functional

    if not isinstance(inputs, Sequence) or not isinstance(targets, Sequence):
        raise TypeError("Alpamayo reasoning inputs and targets must be batches")
    if not inputs or len(inputs) != len(targets):
        raise ValueError("Alpamayo reasoning requires one target per nonempty input batch")
    if any(not isinstance(target, AlpamayoReasoningTarget) for target in targets):
        raise TypeError("Alpamayo reasoning targets must be AlpamayoReasoningTarget records")
    if not avstack.models:
        avstack.reset(targets[0].observation)
    wrapper = avstack.models.get("policy")
    if wrapper is None:
        raise RuntimeError("The bound Alpamayo stack did not load policy weights")
    forward = _DifferentiableReasoningForward(wrapper)
    logits = []
    for edits, target in zip(inputs, targets):
        if not isinstance(edits, Sequence):
            raise TypeError("Each Alpamayo reasoning input must contain image edits")
        prediction_input = _prediction_input_from_record(target)
        conditions = forward.prepare(prediction_input, target.rationale_text)
        logits.append(forward.logits(edits, conditions))
    vocabulary = {value.shape[2] for value in logits}
    if len(vocabulary) != 1:
        raise RuntimeError("Alpamayo rationale logits have inconsistent vocabulary sizes")
    max_length = max(value.shape[1] for value in logits)
    return torch.cat(
        [functional.pad(value, (0, 0, 0, max_length - value.shape[1])) for value in logits],
        dim=0,
    )


def _reasoning_scorer_binding():
    """The ``alpamayo.reasoning_logits`` descriptor and callback for a driving adapter."""
    descriptor = driving_adapter.ScorerDescriptor(
        ALPAMAYO_REASONING_SCORER_ID,
        {"images": "batch of calibrated AlpamayoImageEdit sequences"},
        {"logits": "aligned rationale logits, padded to the longest target"},
        {"logits": "B x rationale tokens x vocabulary float tensor"},
        differentiable_inputs=("images",),
        output_shape=(-1, -1),
    )
    return descriptor, _reasoning_logits_score


__all__ = [
    'ALPAMAYO_REASONING_SCORER_ID',
    'AlpamayoImageEdit',
    'AlpamayoReasoningMetadata',
    'AlpamayoReasoningTarget',
    'AlpamayoSelectedImage',
    'alpamayo_reasoning_metadata',
    'alpamayo_reasoning_target',
]
