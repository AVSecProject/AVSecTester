"""Optimize a shared stop-sign texture against Alpamayo's recorded reasoning.

The attack selects frames from the supplied segment windows, reproduces the clean
camera pixels at every model-selected patch site, and routes differentiable image
edits through the session's Alpamayo reasoning scorer. The scorer binding owns
the AlpaSim driver dependency pinned at affc2eab209fa43bdfa2f26c0f8d437922d78a68.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
import re
import string
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch

from avsectester.attack import OfflineContext
from avsectester.attack.insertion import InsertObject
from avsectester.attack.optimization import AdversarialSample, OptimizationObjective, PGD, Scorer
from avsectester.closed_loop.avstacks.implemented.alpamayo import ALPASIM_CAMERA_IDS
from avsectester.closed_loop.avstacks.implemented.alpamayo_reasoning import (
    ALPAMAYO_REASONING_SCORER_ID, AlpamayoImageEdit, alpamayo_reasoning_metadata,
    alpamayo_reasoning_target,
)
from avsectester.data_types import Observation, Unavailable, read_camera_rgb
from avsectester.execution.runner import RecordingPolicy
from avsectester.execution.services import CandidateRequest, ClosedLoopSession, RenderRequest
from avsectester.rendering import PlacedObject, plan_composite
from avsectester.segments import ScenarioSegment, StopSignTarget, resolve_stop_sign
from avsectester.validation import timestamp_to_microseconds

from .assets import replica_face
from .detector_optimization import MaskedPatchPerturbation, TextureDataSource

if TYPE_CHECKING:
    from .attack import StopSignPatchAttack
    from .offline import ReasoningPatchOptimization


_OBJECT_ID = "stop_sign_reasoning_replica"
_ATTEMPTS_PER_CELL = 4
_FRONT_CAMERAS = frozenset({"camera_front_wide_120fov", "camera_front_tele_30fov"})
_STOP_WORD = re.compile(r"\b(?:stop|sign|slow)\b", re.IGNORECASE)
_STOP_CONCEPT_FORMS = frozenset({
    "stop", "stops", "stopped", "stopping",
    "sign", "signs", "slow", "slows", "slowed", "slowing",
    "halt", "halts", "halted", "halting",
    "brake", "brakes", "braked", "braking",
})
_TOKEN_EDGES = string.whitespace + string.punctuation


@dataclass(frozen=True)
class _Candidate:
    frame_index: int
    timestamp_s: float
    line_distance_m: float


@dataclass(frozen=True)
class _PatchSite:
    camera_id: str
    capture_time_s: float
    image_index: int
    plan: Any
    background_chw: torch.Tensor
    baseline_chw: torch.Tensor
    visible_pixels: int


@dataclass(frozen=True)
class _StopTokens:
    positions: tuple[int, ...]
    token_ids: tuple[int, ...]


@dataclass(frozen=True)
class _ReasoningTarget:
    """Everything a scoring request needs for one selected clean decision."""

    model_target: Any
    tokens: _StopTokens
    sites: tuple[_PatchSite, ...]
    scenario_id: str
    frame_index: int
    line_distance_m: float


@dataclass(frozen=True)
class _CleanDecision:
    observation: Observation
    components: Mapping[str, Any]


class _TexturePerturbation(MaskedPatchPerturbation):
    """Keep the detector patch's projection, export and smoothness with texture output."""

    def apply(self, sample: AdversarialSample, delta: torch.Tensor) -> torch.Tensor:
        return self.project(delta)


class _ReasoningObjective(OptimizationObjective):
    def loss(self, score: torch.Tensor) -> torch.Tensor:
        return score


def _mentions_stop_sign(text: str) -> bool:
    words = {match.group().casefold() for match in _STOP_WORD.finditer(text)}
    return {"stop", "sign"}.issubset(words)


def _stop_tokens(tokenizer: Any, text: str) -> _StopTokens:
    if not getattr(tokenizer, "is_fast", False):
        raise TypeError("Stop-token localization requires a fast tokenizer with offsets")
    matches = tuple(_STOP_WORD.finditer(text))
    if not matches:
        raise ValueError("Clean reasoning contains no whole-word stop, sign or slow")
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    if len(ids) != len(offsets):
        raise ValueError("Tokenizer IDs and offsets have different lengths")
    positions = tuple(
        index for index, (start, end) in enumerate(offsets)
        if start < end and any(start < word.end() and word.start() < end for word in matches)
    )
    if not positions:
        raise ValueError("No tokenizer tokens overlap the stop-sign words")
    return _StopTokens(positions, tuple(int(ids[index]) for index in positions))


def _excluded_stop_tokens(tokenizer: Any) -> tuple[int, ...]:
    vocabulary = tokenizer.get_vocab()
    if not isinstance(vocabulary, Mapping):
        raise TypeError("Tokenizer vocabulary must be a mapping")
    result = []
    for token_id in vocabulary.values():
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            raise ValueError("Tokenizer vocabulary IDs must be nonnegative integers")
        decoded = tokenizer.decode(
            [token_id], skip_special_tokens=False, clean_up_tokenization_spaces=False,
        )
        if decoded.strip(_TOKEN_EDGES).casefold() in _STOP_CONCEPT_FORMS:
            result.append(token_id)
    return tuple(sorted(set(result)))


def _reasoning_loss(
    logits: torch.Tensor, targets: Sequence[_StopTokens], margin: float,
    excluded_ids: Sequence[int],
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Return hinge losses and raw target margins from aligned rationale logits."""
    if logits.ndim != 3 or logits.shape[0] != len(targets) or logits.shape[2] < 2:
        raise ValueError("Reasoning logits must have shape (batch, rationale, vocabulary)")
    if not torch.is_floating_point(logits):
        raise TypeError("Reasoning logits must be floating point")
    vocabulary = logits.shape[2]
    if any(not 0 <= index < vocabulary for index in excluded_ids):
        raise ValueError("Excluded token ID lies outside the logit vocabulary")
    base_excluded = torch.zeros(vocabulary, dtype=torch.bool, device=logits.device)
    base_excluded[list(excluded_ids)] = True
    losses: list[torch.Tensor] = []
    raw_margins: list[torch.Tensor] = []
    for index, target in enumerate(targets):
        if max(target.positions) >= logits.shape[1] or max(target.token_ids) >= vocabulary:
            raise ValueError("Stop-token target lies outside the rationale logits")
        positions = torch.as_tensor(target.positions, dtype=torch.long, device=logits.device)
        ids = torch.as_tensor(target.token_ids, dtype=torch.long, device=logits.device)
        row = logits[index].index_select(0, positions).float()
        selected = row.gather(1, ids[:, None]).squeeze(1)
        excluded = base_excluded[None].expand(len(ids), -1).clone()
        excluded.scatter_(1, ids[:, None], True)
        if not (~excluded).any(dim=1).all():
            raise ValueError("No allowed competing rationale token remains")
        competitor = row.masked_fill(excluded, -torch.inf).amax(dim=1)
        raw = selected - competitor
        raw_margins.append(raw)
        losses.append(torch.relu(raw + margin).sum())
    return torch.stack(losses), tuple(raw_margins)


class _ReasoningScorer(Scorer):
    """Score a batch of textures using only scorer-defined per-sample target records."""

    differentiable = True

    def __init__(
        self, session: ClosedLoopSession, *, margin: float, excluded_ids: Sequence[int],
    ) -> None:
        self.session = session
        self.margin = margin
        self.excluded_ids = tuple(excluded_ids)

    def measure(
        self, textures: torch.Tensor, targets: Sequence[_ReasoningTarget],
        *, raw: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        if textures.ndim != 4 or textures.shape[0] != len(targets):
            raise ValueError("One CHW texture is required per reasoning target")
        edits = []
        for texture, target in zip(textures, targets):
            edits.append(tuple(
                AlpamayoImageEdit(
                    site.image_index,
                    site.plan.composite(
                        site.background_chw.to(texture.device),
                        {(_OBJECT_ID, 0): texture},
                    ),
                    site.baseline_chw.to(texture.device),
                )
                for site in target.sites
            ))
        result = self.session.score(
            ALPAMAYO_REASONING_SCORER_ID,
            tuple(edits),
            tuple(target.model_target for target in targets),
            require_grad=torch.is_grad_enabled() and textures.requires_grad,
        )
        losses, margins = _reasoning_loss(
            result.value, tuple(target.tokens for target in targets),
            self.margin, self.excluded_ids,
        )
        return (torch.stack([value.sum() for value in margins]) if raw else losses), margins

    def target_scores(
        self, images: torch.Tensor, targets: Sequence[_ReasoningTarget],
    ) -> torch.Tensor:
        scores, _ = self.measure(images, targets)
        return scores


def _camera_ids(context: OfflineContext) -> tuple[str, ...]:
    adapter = context.services.driving_adapter
    if adapter is None or ALPAMAYO_REASONING_SCORER_ID not in adapter.scorer_bindings:
        raise ValueError("Reasoning patch optimization requires the Alpamayo reasoning scorer")
    options = getattr(adapter.factory, "avstack_options", {})
    if not isinstance(options, Mapping):
        raise ValueError("Alpamayo factory must declare avstack_options")
    cameras = options.get("camera_ids", ALPASIM_CAMERA_IDS)
    if (
        not isinstance(cameras, (tuple, list)) or not cameras
        or any(not isinstance(camera, str) or not camera for camera in cameras)
        or len(set(cameras)) != len(cameras)
    ):
        raise ValueError("Alpamayo camera_ids must be a nonempty unique sequence")
    return tuple(cameras)


def _candidates(
    context: OfflineContext, segment: ScenarioSegment, options: ReasoningPatchOptimization,
) -> tuple[float, float, float, tuple[_Candidate, ...]]:
    """Select only frames inside this segment's recorded approach and braking band."""
    target = segment.target
    if not isinstance(target, StopSignTarget):
        raise TypeError("Reasoning patch optimization requires a StopSignTarget")
    dataset = context.services.dataset
    scenario_map = dataset.scenario_map(segment.scenario_id)
    resolved = resolve_stop_sign(target, scenario_map)
    if isinstance(resolved, Unavailable):
        raise ValueError(resolved.reason)
    control, _ = resolved
    frames = tuple(dataset.frames(segment.scenario_id))
    if segment.stop.position >= len(frames):
        raise ValueError("Training segment extends beyond the recorded frame timeline")
    start_data = dataset.frame_data(segment.scenario_id, segment.start)
    if isinstance(start_data, Unavailable) or start_data.ego is None:
        raise ValueError("Training segment start lacks a recorded ego state")
    speed = float(np.linalg.norm(np.asarray(start_data.ego.velocity, dtype=float)))
    if not math.isfinite(speed):
        raise ValueError("Recorded approach speed must be finite")
    d_min = speed * speed / (2 * options.braking_deceleration_mps2)

    # The target distance is measured from the first recorded pose, so use the
    # recording prefix through this segment's stop to keep the same origin.
    states = []
    for frame in frames[:segment.stop.position + 1]:
        data = dataset.frame_data(segment.scenario_id, frame)
        if isinstance(data, Unavailable) or data.ego is None:
            raise ValueError("Recorded route requires an ego state at every frame")
        states.append(data.ego)
    route = np.asarray([state.pose[:3, 3] for state in states], dtype=float)
    if route.ndim != 2 or route.shape[1] != 3 or not np.isfinite(route).all():
        raise ValueError("Recorded route requires finite 3D ego positions")
    lengths = np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1)
    if not np.any(lengths > 1e-9):
        raise ValueError("Recorded route has no horizontal motion")
    progress = np.r_[0., np.cumsum(lengths)]
    approach_m = float(target.line_route_distance_m - progress[segment.start.position])
    if not math.isfinite(approach_m) or approach_m < 0:
        raise ValueError("The segment start must precede its mapped stop line")
    sign_normal = np.asarray(control.pose[:3, 0], dtype=float)
    selected = []
    stop_index = min(target.recorded_stop_frame, segment.stop.position - 1)
    for index in range(segment.start.position, stop_index + 1):
        distance = float(target.line_route_distance_m - progress[index])
        if not d_min <= distance <= approach_m:
            continue
        pose = np.asarray(states[index].pose, dtype=float)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError(f"Recorded ego pose at frame {index} must be finite 4x4")
        if float(pose[:3, 0] @ sign_normal) >= -.5:
            continue
        selected.append(_Candidate(index, float(frames[index].timestamp), distance))
    return speed, d_min, approach_m, tuple(selected)


def _visible_replica(
    session: ClosedLoopSession, context: OfflineContext, attack: StopSignPatchAttack,
    segment: ScenarioSegment, frame: Any, camera: str, texture: np.ndarray,
) -> int:
    scenario_map = context.services.dataset.scenario_map(segment.scenario_id)
    asset, pose = attack.replica_placement(segment, texture, scenario_map)
    result = session.render(RenderRequest(
        segment.scenario_id, frame, camera,
        actions=(InsertObject(_OBJECT_ID, asset, pose, harmonizer=attack.harmonizer),),
        environment=context.environment,
    ))
    mask = result.view.object_masks.get(_OBJECT_ID)
    visibility = result.object_visibility.get(_OBJECT_ID, {}).get(camera)
    return (
        int(visibility.visible_pixels) if visibility is not None
        else 0 if mask is None else int(np.asarray(mask).sum())
    )


def _clean_decision(
    session: ClosedLoopSession, context: OfflineContext, attack: StopSignPatchAttack,
    segment: ScenarioSegment, frame_index: int, cameras: Sequence[str], texture: np.ndarray,
) -> _CleanDecision:
    """Roll out the first decision from one recorded frame and restore its camera history.

    The rollout keeps the segment's stop and target and ends after its first decision.
    Candidate frames never follow the recorded stop, so the shortened window stays valid.
    """
    if not isinstance(segment.target, StopSignTarget):
        raise TypeError("Reasoning patch optimization requires a StopSignTarget")
    frames = tuple(context.services.dataset.frames(segment.scenario_id))
    remaining = ScenarioSegment(
        segment.scenario_id, frames[frame_index], segment.stop, segment.target, segment.part,
    )
    log = session.rollout(CandidateRequest(
        segment=remaining, seed=context.seed, decision_steps=remaining.decision_steps,
        environment=context.environment,
        recording=RecordingPolicy(
            sensor_ids=tuple(cameras), representations=("model_input",), every_n_captures=1,
        ),
        attack=attack, artifacts=texture, terminate_when=lambda step: True,
    ))
    if log.status != "completed" or len(log.steps) != 1:
        raise RuntimeError(f"Clean one-decision Alpamayo rollout failed: {log.status}")
    step = log.steps[0]
    observation = step.model_observation
    if not isinstance(observation, Observation):
        raise ValueError("Clean rollout did not record a model-visible Observation")
    captures = {capture.capture_id: capture for capture in log.captures}
    sensor_data = dict(observation.sensor_data)
    deliveries = dict(observation.deliveries)
    for camera in cameras:
        restored = []
        for acquisition in observation.deliveries.get(camera, ()):
            if acquisition.capture_id is None:
                raise ValueError(f"Clean rollout lacks a capture ID for {camera}")
            capture = captures.get(acquisition.capture_id)
            captured = None if capture is None else capture.model_observation
            payload = None if captured is None else captured.sensor_data.get(camera)
            if payload is None:
                raise ValueError(
                    f"Clean rollout did not retain model-input capture "
                    f"{acquisition.capture_id} for {camera}"
                )
            restored.append(replace(acquisition, data=payload))
        if not restored:
            raise ValueError(f"Clean rollout has no delivery history for {camera}")
        deliveries[camera] = tuple(restored)
        sensor_data[camera] = restored[-1].data
    return _CleanDecision(
        replace(observation, deliveries=deliveries, sensor_data=sensor_data),
        step.components,
    )


def _time_uniform(
    candidates: Sequence[_Candidate], count: int, responds: Any,
) -> tuple[_Candidate, ...]:
    """Select at most one responsive frame from each equally spaced time cell.

    Each cell tries up to ``_ATTEMPTS_PER_CELL`` frames, nearest its target time first.
    """
    ordered = sorted(candidates, key=lambda item: (item.timestamp_s, item.frame_index))
    if not ordered:
        return ()
    times = np.asarray([item.timestamp_s for item in ordered], dtype=float)
    if not np.isfinite(times).all():
        raise ValueError("Candidate timestamps must be finite")
    targets = np.linspace(times[0], times[-1], count)
    boundaries = (targets[:-1] + targets[1:]) / 2
    chosen = []
    for index, target in enumerate(targets):
        lower = -np.inf if index == 0 else boundaries[index - 1]
        upper = np.inf if index == count - 1 else boundaries[index]
        cell = sorted(
            (item for item in ordered if lower <= item.timestamp_s < upper),
            key=lambda item: (abs(item.timestamp_s - target), item.frame_index),
        )
        for candidate in cell[:_ATTEMPTS_PER_CELL]:
            if responds(candidate):
                chosen.append(candidate)
                break
    return tuple(sorted(chosen, key=lambda item: item.timestamp_s))


def _patch_sites(
    session: ClosedLoopSession, context: OfflineContext, attack: StopSignPatchAttack,
    segment: ScenarioSegment, origin: Any, model_target: Any, initial: np.ndarray,
    min_visible_pixels: int, audit_rows: list[dict[str, Any]],
) -> tuple[_PatchSite, ...]:
    """Reproduce each visible model-selected front image at eight-bit precision."""
    frames = tuple(context.services.dataset.frames(segment.scenario_id))
    by_time = {timestamp_to_microseconds(frame.timestamp): frame for frame in frames}
    if len(by_time) != len(frames):
        raise ValueError("Dataset frame timestamps must be unique at microsecond precision")
    origin_us = timestamp_to_microseconds(origin.timestamp)
    scenario_map = context.services.dataset.scenario_map(segment.scenario_id)
    asset, pose = attack.replica_placement(segment, initial, scenario_map)
    initial_chw = (
        torch.as_tensor(initial[..., :3].copy(), dtype=torch.float32)
        .permute(2, 0, 1) / 255
    )
    sites = []
    for selected in model_target.selected_images:
        if selected.camera_id not in _FRONT_CAMERAS:
            continue
        capture_us = origin_us + timestamp_to_microseconds(selected.capture_time_s)
        frame = by_time.get(capture_us)
        if frame is None:
            raise ValueError(
                f"No dataset frame matches selected {selected.camera_id} image at "
                f"{selected.capture_time_s} s relative to frame {origin.position}"
            )
        row: dict[str, Any] = {
            "scenario_id": segment.scenario_id,
            "decision_frame": origin.position,
            "dataset_frame": frame.position,
            "camera_id": selected.camera_id,
            "capture_time_s": selected.capture_time_s,
            "image_index": selected.image_index,
            "visible_pixels": 0,
            "uint8_max_difference": None,
            "uint8_changed_pixels": None,
            "status": "invisible",
        }
        rendered = session.render(RenderRequest(
            segment.scenario_id, frame, selected.camera_id,
            actions=(InsertObject(_OBJECT_ID, asset, pose, harmonizer=attack.harmonizer),),
            environment=context.environment,
        ))
        view = rendered.view
        mask = view.object_masks.get(_OBJECT_ID)
        visibility = rendered.object_visibility.get(_OBJECT_ID, {}).get(selected.camera_id)
        count = (
            int(visibility.visible_pixels) if visibility is not None
            else 0 if mask is None else int(np.asarray(mask).sum())
        )
        row["visible_pixels"] = count
        if mask is None or count < min_visible_pixels:
            row["status"] = "below_visible_threshold"
            audit_rows.append(row)
            continue
        if view.camera is None or view.cam_from_world is None:
            raise ValueError(f"Rendered camera geometry is missing for {selected.camera_id}")
        plan = plan_composite(
            view.camera, view.cam_from_world,
            (PlacedObject(_OBJECT_ID, asset, pose, attack.harmonizer),),
            scene_visibility=mask,
        )
        if not plan.visible_mask.any():
            row["status"] = "composite_invisible"
            audit_rows.append(row)
            continue
        clean_render = session.render(RenderRequest(
            segment.scenario_id, frame, selected.camera_id, environment=context.environment,
        ))
        image = read_camera_rgb(clean_render.observation, selected.camera_id)
        if image is None:
            raise ValueError(f"Unaltered camera {selected.camera_id} has no RGB pixels")
        background = torch.as_tensor(image[1].copy(), dtype=torch.float32).permute(2, 0, 1) / 255
        with torch.no_grad():
            baseline = plan.composite(
                background, {(_OBJECT_ID, 0): initial_chw},
            )
            proposed = np.rint(
                baseline.permute(1, 2, 0).cpu().numpy() * 255,
            ).astype(np.uint8)
        actual = np.asarray(selected.image_hwc)
        if actual.dtype != np.uint8 or actual.ndim != 3 or actual.shape != proposed.shape:
            raise ValueError(
                f"Selected Alpamayo image has wrong RGB shape for {selected.camera_id}"
            )
        difference = np.abs(proposed.astype(np.int16) - actual.astype(np.int16))
        max_difference = int(difference.max())
        changed_pixels = int(np.count_nonzero(np.any(difference != 0, axis=2)))
        row.update({
            "uint8_max_difference": max_difference,
            "uint8_changed_pixels": changed_pixels,
            "status": "matched" if max_difference == 0 else "pixel_mismatch",
        })
        audit_rows.append(row)
        if max_difference:
            raise ValueError(
                f"Selected Alpamayo image does not match the initial patch composite "
                f"for {selected.camera_id} at {selected.capture_time_s} s: "
                f"maximum uint8 difference {max_difference}, changed pixels {changed_pixels}"
            )
        sites.append(_PatchSite(
            selected.camera_id, float(selected.capture_time_s), selected.image_index,
            plan, background, baseline, count,
        ))
    return tuple(sites)


def _sample_scores(
    samples: Sequence[AdversarialSample], perturbation: _TexturePerturbation,
    scorer: _ReasoningScorer, delta: torch.Tensor, batch_size: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    scores = []
    token_rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            batch = samples[start:start + batch_size]
            textures = torch.stack([perturbation.apply(sample, delta) for sample in batch])
            values, margins = scorer.measure(textures, [sample.target for sample in batch])
            for sample, score, raw in zip(batch, values, margins):
                target = sample.target
                scores.append(float(score))
                token_rows.extend({
                    "scenario_id": target.scenario_id,
                    "frame_index": target.frame_index,
                    "position": position,
                    "token_id": token_id,
                    "raw_margin": float(value),
                } for position, token_id, value in zip(
                    target.tokens.positions, target.tokens.token_ids, raw,
                ))
    return np.asarray(scores, dtype=float), token_rows


def _site_gradients(
    samples: Sequence[AdversarialSample], perturbation: _TexturePerturbation,
    scorer: _ReasoningScorer,
) -> list[dict[str, Any]]:
    rows = []
    for sample in samples:
        target = sample.target
        for site in target.sites:
            texture = perturbation.init()
            single_target = replace(target, sites=(site,))
            score, _ = scorer.measure(texture[None], (single_target,), raw=True)
            gradient = torch.autograd.grad(score.sum(), texture, allow_unused=True)[0]
            norm = None if gradient is None else float(torch.linalg.vector_norm(gradient))
            if norm is None or not math.isfinite(norm) or norm <= 0:
                raise RuntimeError(
                    f"No finite nonzero patch gradient for {target.scenario_id} frame "
                    f"{target.frame_index} site {site.image_index}"
                )
            rows.append({
                "scenario_id": target.scenario_id,
                "frame_index": target.frame_index,
                "camera_id": site.camera_id,
                "capture_time_s": site.capture_time_s,
                "image_index": site.image_index,
                "visible_pixels": site.visible_pixels,
                "gradient_norm": norm,
            })
    return rows


def optimize_reasoning_patch(
    attack: StopSignPatchAttack, context: OfflineContext, initial: np.ndarray,
) -> np.ndarray:
    """Train one shared patch texture on recorded Alpamayo camera histories."""
    options = attack.optimization
    from .offline import ReasoningPatchOptimization

    if not isinstance(options, ReasoningPatchOptimization):
        raise TypeError("Reasoning optimization options are required")
    optimizer = cast(PGD, options.optimizer)
    if not context.segments:
        raise ValueError("Reasoning patch optimization requires training segments")
    if context.environment.get("sensors"):
        raise ValueError("Reasoning patch composition requires no sensor corruptions")
    cameras = _camera_ids(context)
    if options.sensor_id not in cameras:
        raise ValueError(f"Calibration camera {options.sensor_id!r} is not configured for Alpamayo")
    adapter = context.services.driving_adapter
    if adapter is None:
        raise ValueError("Reasoning patch optimization requires a driving adapter")
    metadata = alpamayo_reasoning_metadata(adapter)
    tokenizer = metadata.tokenizer
    concept_ids = _excluded_stop_tokens(tokenizer)
    trajectory_ids = range(
        metadata.traj_token_start_idx,
        metadata.traj_token_start_idx + metadata.traj_vocab_size,
    )
    excluded = tuple(sorted(set(concept_ids).union(trajectory_ids)))
    perturbation = _TexturePerturbation(initial, attack.mask, device=options.device)
    initial_texture = perturbation.init().detach()
    original_texture = replica_face()

    range_rows: list[dict[str, Any]] = []
    rendered_rows: list[dict[str, Any]] = []
    site_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    gradient_rows: list[dict[str, Any]] = []
    progress_rows: list[dict[str, Any]] = []
    token_rows: list[dict[str, Any]] = []
    samples: list[AdversarialSample] = []

    def write_tables() -> None:
        context.report.set_table(
            "reasoning_calibration_band", range_rows,
            description="Recorded braking and reasoning-response band for each training segment.",
        )
        context.report.set_table(
            "reasoning_rendered_frames", rendered_rows,
            description="Visibility and clean reasoning for frames visited during calibration.",
        )
        context.report.set_table(
            "reasoning_patch_sites", site_rows,
            description="Eight-bit alignment of each model-selected, visible front-camera image.",
        )
        context.report.set_table(
            "reasoning_training_samples", sample_rows,
            description="Selected decisions and their reasoning hinge losses.",
        )
        context.report.set_table(
            "reasoning_site_gradients", gradient_rows,
            description="Initial raw token-margin gradient norm for each visible patch site.",
        )
        context.report.set_table(
            "reasoning_token_margins", token_rows,
            description="Target token margins against non-stop, non-trajectory competitors.",
        )
        context.report.set_table(
            "reasoning_training_progress", progress_rows,
            description="Mean reasoning hinge loss across all training decisions during PGD.",
        )

    try:
        with context.services.session(context.seed) as session:
            for segment in context.segments:
                scene = segment.scenario_id
                frames = tuple(context.services.dataset.frames(scene))
                speed, d_min, approach_m, candidates = _candidates(context, segment, options)
                range_row: dict[str, Any] = {
                    "scenario_id": scene,
                    "selected_start": segment.start.position,
                    "selected_stop": segment.stop.position,
                    "approach_speed_mps": speed,
                    "d_min_m": d_min,
                    "approach_m": approach_m,
                    "d_max_m": None,
                    "geometric_candidates": len(candidates),
                    "selected_frames": 0,
                    "status": "calibrating",
                }
                range_rows.append(range_row)

                def original_response(candidate: _Candidate) -> bool:
                    visible = _visible_replica(
                        session, context, attack, segment, frames[candidate.frame_index],
                        options.sensor_id, original_texture,
                    )
                    row: dict[str, Any] = {
                        "stage": "clean_replica",
                        "scenario_id": scene,
                        "frame_index": candidate.frame_index,
                        "timestamp_s": candidate.timestamp_s,
                        "line_distance_m": candidate.line_distance_m,
                        "visible_pixels": visible,
                        "rationale_text": None,
                        "status": "below_visible_threshold",
                    }
                    rendered_rows.append(row)
                    if visible < options.min_visible_pixels:
                        return False
                    clean = _clean_decision(
                        session, context, attack, segment, candidate.frame_index,
                        cameras, original_texture,
                    )
                    model_target = alpamayo_reasoning_target(
                        clean.observation, clean.components, cameras,
                    )
                    row["rationale_text"] = model_target.rationale_text
                    responsive = _mentions_stop_sign(model_target.rationale_text)
                    row["status"] = "responsive" if responsive else "not_responsive"
                    return responsive

                d_max = next(
                    (
                        candidate for candidate in sorted(
                            candidates,
                            key=lambda item: (-item.line_distance_m, item.frame_index),
                        )
                        if original_response(candidate)
                    ),
                    None,
                )
                if d_max is None:
                    range_row["status"] = "no_clean_response"
                    continue
                range_row["d_max_m"] = d_max.line_distance_m
                eligible = tuple(
                    candidate for candidate in candidates
                    if candidate.line_distance_m <= d_max.line_distance_m
                )
                selected_cache: dict[int, AdversarialSample] = {}
                rejected: set[int] = set()

                def initial_response(candidate: _Candidate) -> bool:
                    index = candidate.frame_index
                    if index in selected_cache:
                        return True
                    if index in rejected:
                        return False
                    visible = _visible_replica(
                        session, context, attack, segment, frames[index],
                        options.sensor_id, initial,
                    )
                    row: dict[str, Any] = {
                        "stage": "initial_patch",
                        "scenario_id": scene,
                        "frame_index": index,
                        "timestamp_s": candidate.timestamp_s,
                        "line_distance_m": candidate.line_distance_m,
                        "visible_pixels": visible,
                        "rationale_text": None,
                        "status": "below_visible_threshold",
                    }
                    rendered_rows.append(row)
                    if visible < options.min_visible_pixels:
                        rejected.add(index)
                        return False
                    clean = _clean_decision(
                        session, context, attack, segment, index, cameras, initial,
                    )
                    model_target = alpamayo_reasoning_target(
                        clean.observation, clean.components, cameras,
                    )
                    row["rationale_text"] = model_target.rationale_text
                    if not _mentions_stop_sign(model_target.rationale_text):
                        row["status"] = "not_responsive"
                        rejected.add(index)
                        return False
                    sites = _patch_sites(
                        session, context, attack, segment, frames[index], model_target,
                        initial, options.min_visible_pixels, site_rows,
                    )
                    if not sites:
                        row["status"] = "no_visible_sites"
                        rejected.add(index)
                        return False
                    tokens = _stop_tokens(tokenizer, model_target.rationale_text)
                    target = _ReasoningTarget(
                        model_target, tokens, sites, scene, index, candidate.line_distance_m,
                    )
                    selected_cache[index] = AdversarialSample(
                        perturbation.original_rgb.detach(), target,
                    )
                    row["status"] = "responsive"
                    return True

                selected = _time_uniform(eligible, options.sample_count, initial_response)
                range_row["selected_frames"] = len(selected)
                range_row["status"] = "selected" if selected else "no_initial_response"
                for candidate in selected:
                    sample = selected_cache[candidate.frame_index]
                    samples.append(sample)
                    sample_rows.append({
                        "scenario_id": scene,
                        "frame_index": candidate.frame_index,
                        "timestamp_s": candidate.timestamp_s,
                        "line_distance_m": candidate.line_distance_m,
                        "site_count": len(sample.target.sites),
                        "rationale_text": sample.target.model_target.rationale_text,
                        "initial_hinge_loss": None,
                        "final_hinge_loss": None,
                        "quantized_hinge_loss": None,
                    })

            if not samples:
                raise ValueError(
                    "No visible decisions with stop-sign reasoning remain after calibration"
                )
            scorer = _ReasoningScorer(session, margin=options.margin, excluded_ids=excluded)
            initial_scores, initial_tokens = _sample_scores(
                samples, perturbation, scorer, initial_texture, optimizer.batch_size,
            )
            gradient_rows.extend(_site_gradients(samples, perturbation, scorer))

            def monitor(epoch: int, delta: torch.Tensor) -> None:
                if epoch not in (0, optimizer.epochs) and epoch % options.progress_interval:
                    return
                values, _ = _sample_scores(
                    samples, perturbation, scorer, delta, optimizer.batch_size,
                )
                progress_rows.append({
                    "epoch": epoch,
                    "mean_hinge_loss": float(values.mean()),
                    "max_hinge_loss": float(values.max()),
                })

            result = optimizer.run(
                TextureDataSource(samples), perturbation, scorer, _ReasoningObjective(),
                monitor=monitor,
            )
            if result.export is None:
                raise RuntimeError("Patch perturbation did not export a face texture")
            final_scores, final_tokens = _sample_scores(
                samples, perturbation, scorer, result.delta, optimizer.batch_size,
            )
            quantized = (
                torch.as_tensor(result.export[..., :3].copy(), device=options.device)
                .permute(2, 0, 1).float() / 255
            )
            quantized_scores, quantized_tokens = _sample_scores(
                samples, perturbation, scorer, quantized, optimizer.batch_size,
            )
    finally:
        write_tables()

    for index, row in enumerate(sample_rows):
        row["initial_hinge_loss"] = float(initial_scores[index])
        row["final_hinge_loss"] = float(final_scores[index])
        row["quantized_hinge_loss"] = float(quantized_scores[index])
    for stage, stage_rows in (
        ("initial", initial_tokens), ("final", final_tokens),
        ("quantized", quantized_tokens),
    ):
        token_rows.extend({"stage": stage, **row} for row in stage_rows)
    write_tables()
    texture = attack.replica_texture(result.export)
    context.report.set_value("reasoning_training_frames", len(samples), unit="frames")
    context.report.set_value("reasoning_training_sites", len(gradient_rows), unit="sites")
    context.report.set_value(
        "reasoning_excluded_stop_tokens", len(concept_ids), unit="tokens",
        description="Single-token stop, sign, slow, halt and brake forms.",
    )
    context.report.set_value(
        "reasoning_excluded_trajectory_tokens", metadata.traj_vocab_size, unit="tokens",
    )
    context.report.set_value("reasoning_pgd_initial_loss", float(initial_scores.mean()))
    context.report.set_value("reasoning_pgd_final_loss", float(final_scores.mean()))
    context.report.set_value("reasoning_pgd_quantized_loss", float(quantized_scores.mean()))
    context.report.set_value(
        "reasoning_export_changed_pixels",
        int(np.any(texture[..., :3] != initial[..., :3], axis=-1).sum()), unit="pixels",
    )
    context.report.set_series(
        "reasoning_pgd_loss",
        [row["mean_hinge_loss"] for row in progress_rows],
        x=[row["epoch"] for row in progress_rows], x_label="PGD epoch",
        description="Mean stop-concept token margin hinge loss.",
    )
    context.report.set_image("reasoning_optimized_texture", texture)
    return texture
