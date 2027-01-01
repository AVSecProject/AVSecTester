"""White-box optimization of the patch against a policy's reasoning or plan.

Training decisions are clean first decisions behind the host vehicle. The patch is placed in
every selected image of the attacked cameras, including the image history. The shared policy
optimization supplies the losses and the PGD run.
"""
from __future__ import annotations

from dataclasses import replace
import logging
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch

from avsectester.attacks.optimization.policy import (
    PatchSite, PlanningObjective, PolicyObjective, PolicySample, ReasoningObjective,
    optimize_policy_patch, policy_scoring, recorded_route, selected_frames,
)
from avsectester.closed_loop.avstacks import PolicyTarget

from .patch_rendering import TexturePerturbation, spread_frames, view_patches

if TYPE_CHECKING:
    from avsectester.attacks.optimization import PGD
    from .offline import PolicyHidingOptimization

logger = logging.getLogger(__name__)


def _objective(options: PolicyHidingOptimization, scoring: Any) -> PolicyObjective:
    from .offline import PlanningHidingOptimization, ReasoningHidingOptimization

    if isinstance(options, PlanningHidingOptimization):
        return PlanningObjective(options, scoring)
    reasoning = cast(ReasoningHidingOptimization, options)
    return ReasoningObjective(reasoning, scoring, reasoning.vehicle_words)


def _patch_sites(session, attack, context, segment, origin, target: PolicyTarget,
                 min_visible_pixels: int, device: str) -> tuple[PatchSite, ...]:
    """Render the patch into every attacked image that the policy selected for one decision."""
    frames = session.services.dataset.frames(segment.scenario_id)
    sites = []
    selection = tuple(selected_frames(target, frames, origin, attack.sensors))
    views = {}
    for frame in {frame.position: frame for _, frame in selection}.values():
        cameras = tuple(image.camera_id for image, other in selection if other == frame)
        for camera, view in view_patches(session, attack, segment, frame, cameras,
                                         context.environment).items():
            views[camera, frame.position] = view
    for selected, frame in selection:
        view = views[selected.camera_id, frame.position]
        if view is None or view.visible_pixels < min_visible_pixels:
            continue
        clean = torch.as_tensor(np.array(selected.image_hwc)).permute(2, 0, 1).float() / 255
        if clean.shape != view.black.shape:
            raise ValueError(f"The policy input of {selected.camera_id} is not the camera image")
        # Every optimization step reads these images, so keep them on the optimization device.
        view = replace(view, black=view.black.to(device), white=view.white.to(device))
        sites.append(PatchSite(selected, clean.to(device), view.composite, view.visible_pixels))
    return tuple(sites)


def optimize_policy(attack, context, options: PolicyHidingOptimization) -> np.ndarray:
    """Optimize one texture over clean decisions that react to the lead vehicle."""
    scoring = policy_scoring(context.services.driving_adapter)
    if unread := set(attack.sensors) - set(scoring.camera_ids):
        raise ValueError(f"The policy does not read the attacked cameras {sorted(unread)}")
    objective = _objective(options, scoring)
    dataset = context.services.dataset
    samples: list[PolicySample] = []
    rows: list[dict[str, Any]] = []
    with context.services.session(context.seed) as session:
        for segment in context.segments:
            route = recorded_route(dataset, segment.scenario_id)
            for frame in spread_frames(session, segment, options.samples_per_segment):
                clean = session.first_decision(segment, frame, scoring.camera_ids,
                                               environment=context.environment, attack=None)
                target = scoring.decision_target(clean.observation, clean.components)
                goal = objective.sample_goal(
                    target, route_xy=route,
                    ego_pose=dataset.frame_data(segment.scenario_id, frame).ego.pose)
                sites = () if goal is None else _patch_sites(
                    session, attack, context, segment, frame, target, options.min_visible_pixels,
                    options.device)
                rows.append({"scenario_id": segment.scenario_id, "frame_index": frame.position,
                             "reasoning_text": target.reasoning_text,
                             "responsive": goal is not None, "patched_images": len(sites)})
                logger.info("Training decision: %s", rows[-1])
                if sites:
                    samples.append(PolicySample(target, sites, goal, segment.scenario_id,
                                                frame.position))
        context.report.set_table(
            f"{objective.name}_tried_decisions", rows,
            description="Clean decisions tried as training samples.",
            columns={"scenario_id": "Dataset scenario.", "frame_index": "Decision frame position.",
                     "reasoning_text": "Clean reasoning text.",
                     "responsive": "Whether the clean output differs from the attack's goal.",
                     "patched_images": "Policy input images that show the patch."})
        if not samples:
            raise ValueError("No training decision reacts to the vehicle while the patch is visible")
        algorithm = cast("PGD", options.algorithm)
        result = optimize_policy_patch(
            session, context.report, objective, samples,
            TexturePerturbation(options.size, options.device, algorithm.seed), algorithm,
            progress_interval=options.progress_interval)
        texture = cast(np.ndarray, result.export)
        context.report.set_image("optimized_patch", texture, description="Optimized patch texture.")
        return texture
