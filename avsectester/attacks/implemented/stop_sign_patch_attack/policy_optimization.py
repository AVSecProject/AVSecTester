"""White-box optimization of the stop-sign patch against a policy's reasoning or plan.

This module selects training decisions in the recorded approach and reproduces the patch at
every selected front-camera image with 8-bit accuracy. The shared policy optimization supplies
the losses and the PGD run.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch

from avsectester.attacks import OfflineContext
from avsectester.attacks.insertion import InsertObject
from avsectester.attacks.optimization import AdversarialSample, PGD
from avsectester.attacks.optimization.policy import (
    PatchSite, PlanningObjective, PolicyObjective, PolicySample, ReasoningObjective,
    optimize_policy_patch, policy_scoring, recorded_route, selected_frames,
)
from avsectester.closed_loop.avstacks import PolicyTarget
from avsectester.data_types import Unavailable, read_camera_rgb
from avsectester.execution.services import ClosedLoopSession, RenderRequest
from avsectester.rendering import PlacedObject, plan_composite
from avsectester.segments import ScenarioSegment, StopSignTarget, resolve_stop_sign

from .assets import replica_face
from .detector_optimization import MaskedPatchPerturbation

if TYPE_CHECKING:
    from .attack import StopSignPatchAttack
    from .offline import PolicyPatchOptimization


_OBJECT_ID = "stop_sign_policy_replica"
_ATTEMPTS_PER_CELL = 4
_FRONT_CAMERAS = frozenset({"camera_front_wide_120fov", "camera_front_tele_30fov"})
_STOP_WORDS = ("stop", "sign", "slow")
_STOP_CONCEPT_FORMS = frozenset({
    "stop", "stops", "stopped", "stopping",
    "sign", "signs", "slow", "slows", "slowed", "slowing",
    "halt", "halts", "halted", "halting",
    "brake", "brakes", "braked", "braking",
})


@dataclass(frozen=True)
class _Candidate:
    frame_index: int
    timestamp_s: float
    line_distance_m: float


class _TexturePerturbation(MaskedPatchPerturbation):
    """Keep the detector patch's projection, export and smoothness with texture output."""

    def apply(self, sample: AdversarialSample, delta: torch.Tensor) -> torch.Tensor:
        return self.project(delta)


def _objective(options: PolicyPatchOptimization, scoring: Any) -> PolicyObjective:
    from .offline import PlanningPatchOptimization

    if isinstance(options, PlanningPatchOptimization):
        return PlanningObjective(options, scoring)
    return ReasoningObjective(options, scoring, _STOP_WORDS, required_words=("stop", "sign"),
                              excluded_words=_STOP_CONCEPT_FORMS)


def _candidates(
    context: OfflineContext, segment: ScenarioSegment, options: PolicyPatchOptimization,
) -> tuple[float, float, float, tuple[_Candidate, ...]]:
    """Select only frames inside this segment's recorded approach and braking band."""
    target = segment.target
    if not isinstance(target, StopSignTarget):
        raise TypeError("Policy patch optimization requires a StopSignTarget")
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
    segment: ScenarioSegment, origin: Any, target: PolicyTarget, initial: np.ndarray,
    min_visible_pixels: int, audit_rows: list[dict[str, Any]],
) -> tuple[PatchSite, ...]:
    """Reproduce each visible model-selected front image at eight-bit precision."""
    frames = context.services.dataset.frames(segment.scenario_id)
    scenario_map = context.services.dataset.scenario_map(segment.scenario_id)
    asset, pose = attack.replica_placement(segment, initial, scenario_map)
    initial_chw = (
        torch.as_tensor(initial[..., :3].copy(), dtype=torch.float32)
        .permute(2, 0, 1) / 255
    )
    sites = []
    for selected, frame in selected_frames(target, frames, origin, _FRONT_CAMERAS):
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
                f"Selected policy image has wrong RGB shape for {selected.camera_id}"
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
                f"Selected policy image does not match the initial patch composite "
                f"for {selected.camera_id} at {selected.capture_time_s} s: "
                f"maximum uint8 difference {max_difference}, changed pixels {changed_pixels}"
            )
        sites.append(PatchSite(
            selected, baseline,
            lambda texture, plan=plan, background=background: plan.composite(
                background.to(texture.device), {(_OBJECT_ID, 0): texture}),
            count,
        ))
    return tuple(sites)


def optimize_policy_texture(
    attack: StopSignPatchAttack, context: OfflineContext, initial: np.ndarray,
) -> np.ndarray:
    """Train one shared patch texture on recorded camera histories of the policy."""
    options = cast("PolicyPatchOptimization", attack.optimization)
    if not context.segments:
        raise ValueError("Policy patch optimization requires training segments")
    if context.environment.get("sensors"):
        raise ValueError("Policy patch composition requires no sensor corruptions")
    scoring = policy_scoring(context.services.driving_adapter)
    cameras = scoring.camera_ids
    if options.sensor_id not in cameras:
        raise ValueError(f"The policy does not read calibration camera {options.sensor_id!r}")
    objective = _objective(options, scoring)
    dataset = context.services.dataset
    range_rows: list[dict[str, Any]] = []
    rendered_rows: list[dict[str, Any]] = []
    site_rows: list[dict[str, Any]] = []
    samples: list[PolicySample] = []
    original_texture = replica_face()

    def write_tables() -> None:
        name = objective.name
        context.report.set_table(
            f"{name}_calibration_band", range_rows,
            description="Recorded braking and response band for each training segment.",
        )
        context.report.set_table(
            f"{name}_rendered_frames", rendered_rows,
            description="Visibility and policy response for frames visited during calibration.",
        )
        context.report.set_table(
            f"{name}_patch_sites", site_rows,
            description="Eight-bit alignment of each selected, visible front-camera image.",
        )

    try:
        with context.services.session(context.seed) as session:
            for segment in context.segments:
                scene = segment.scenario_id
                frames = tuple(dataset.frames(scene))
                route = recorded_route(dataset, scene)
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

                def respond(candidate: _Candidate, stage: str, texture: np.ndarray):
                    """Return the row, decision and goal if the policy reacts to the sign."""
                    frame = frames[candidate.frame_index]
                    row: dict[str, Any] = {
                        "stage": stage,
                        "scenario_id": scene,
                        "frame_index": candidate.frame_index,
                        "timestamp_s": candidate.timestamp_s,
                        "line_distance_m": candidate.line_distance_m,
                        "visible_pixels": _visible_replica(
                            session, context, attack, segment, frame, options.sensor_id, texture),
                        "reasoning_text": None,
                        "status": "below_visible_threshold",
                    }
                    rendered_rows.append(row)
                    if row["visible_pixels"] < options.min_visible_pixels:
                        return None
                    decision = session.first_decision(
                        segment, frame, cameras, environment=context.environment,
                        attack=attack, artifacts=texture,
                    )
                    target = scoring.decision_target(decision.observation, decision.components)
                    row["reasoning_text"] = target.reasoning_text
                    goal = objective.sample_goal(
                        target, route_xy=route,
                        ego_pose=dataset.frame_data(scene, frame).ego.pose)
                    row["status"] = "not_responsive" if goal is None else "responsive"
                    return None if goal is None else (row, target, goal)

                d_max = next((
                    candidate for candidate in sorted(
                        candidates, key=lambda item: (-item.line_distance_m, item.frame_index))
                    if respond(candidate, "clean_replica", original_texture) is not None
                ), None)
                if d_max is None:
                    range_row["status"] = "no_clean_response"
                    continue
                range_row["d_max_m"] = d_max.line_distance_m
                eligible = tuple(candidate for candidate in candidates
                                 if candidate.line_distance_m <= d_max.line_distance_m)
                cache: dict[int, PolicySample | None] = {}

                def initial_response(candidate: _Candidate) -> bool:
                    index = candidate.frame_index
                    if index not in cache:
                        cache[index] = None
                        response = respond(candidate, "initial_patch", initial)
                        if response is not None:
                            row, target, goal = response
                            sites = _patch_sites(
                                session, context, attack, segment, frames[index], target,
                                initial, options.min_visible_pixels, site_rows,
                            )
                            if sites:
                                cache[index] = PolicySample(target, sites, goal, scene, index)
                            else:
                                row["status"] = "no_visible_sites"
                    return cache[index] is not None

                selected = [cache[item.frame_index] for item in _time_uniform(
                    eligible, options.sample_count, initial_response)]
                samples += [sample for sample in selected if sample is not None]
                range_row["selected_frames"] = len(selected)
                range_row["status"] = "selected" if selected else "no_initial_response"

            if not samples:
                raise ValueError(
                    "No visible decision that reacts to the stop sign remains after calibration")
            result = optimize_policy_patch(
                session, context.report, objective, samples,
                _TexturePerturbation(initial, attack.mask, device=options.device),
                cast(PGD, options.optimizer), progress_interval=options.progress_interval,
            )
    finally:
        write_tables()
    texture = attack.replica_texture(cast(np.ndarray, result.export))
    context.report.set_value(
        f"{objective.name}_export_changed_pixels",
        int(np.any(texture[..., :3] != initial[..., :3], axis=-1).sum()), unit="pixels",
    )
    context.report.set_image(f"{objective.name}_optimized_texture", texture)
    return texture
