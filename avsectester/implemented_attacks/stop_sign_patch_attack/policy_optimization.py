"""White-box PGD on the patch, backpropagating through the Alpamayo policy itself.

Unlike ``detector_optimization`` (which attacks a separate detector) this optimizes the planned
trajectory of the end-to-end policy. Approach frames are selected geometrically from the attack's
``min_approach_m``/``approach_m`` window, each decision's multi-camera context is rendered once with
the existing session renderer, and the patch is composited differentiably into the sign-bearing
camera frame (reusing ``MaskedPatchPerturbation``). ``DifferentiableAlpamayoPolicy`` turns that into
a planned trajectory, and framework ``PGD`` minimizes a keep-driving objective on the planned speed.

Reuses, rather than re-implements: ``MaskedPatchPerturbation``/``TextureDataSource``/``_colors`` from
``detector_optimization``; the session render primitives (``RenderRequest``, ``plan_composite``,
``read_camera_rgb``, ``project_box``, ``InsertObject``); the loaded ``Alpamayo15Model`` and its own
input construction via ``DifferentiableAlpamayoPolicy``; the ``AlpamayoAVStack`` pose/timestamp
helpers; and the framework ``PGD`` optimizer.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING, cast

import numpy as np
import torch

from avsectester.attack import OfflineContext
from avsectester.attack.insertion import InsertObject
from avsectester.attack.optimization import AdversarialSample, OptimizationObjective, Scorer
from avsectester.closed_loop.avstacks.implemented.alpamayo_differentiable import (
    DifferentiableAlpamayoPolicy, planned_min_speed)
from avsectester.data_types import TargetSpec, read_camera_rgb
from avsectester.execution.services import ClosedLoopSession, RenderRequest
from avsectester.geometry.projection import project_box
from avsectester.rendering import PlacedObject, plan_composite

from .assets import replica_face
from .detector_optimization import MaskedPatchPerturbation, TextureDataSource, _colors
from .metabuilder import control_from_user_data, route_progress
from .online import REPLICA_OBJECT_ID

if TYPE_CHECKING:
    from .attack import StopSignPatchAttack
    from .offline import PolicyGradientPatchOptimization


class KeepDrivingObjective(OptimizationObjective):
    """Penalize a planned minimum speed below ``stop_speed_mps + margin`` (keep the planner moving).

    ``loss = max(0, (stop_speed_mps + margin) - planned_min_speed)``. Lower loss means a more
    successful attack: the planner keeps driving through the sign instead of braking.
    """

    def __init__(self, stop_speed_mps: float, margin: float) -> None:
        self.threshold = float(stop_speed_mps) + float(margin)

    def loss(self, score: Any) -> Any:
        excess = self.threshold - score
        return (excess + abs(excess)) / 2  # max(0, threshold - score) for tensors and arrays


class PlannerScorer(Scorer):
    """Score each composited sign-camera frame by the policy's differentiable planned min speed.

    Stateful: holds each decision's full captured context, keyed by ``id(sample.target)`` (the same
    object ``PGD`` passes back), so the multi-camera forward can be reconstructed from the single
    composited image ``PGD`` provides. Returns a ``(B,)`` tensor differentiable in the images.
    """

    differentiable = True

    def __init__(self, policy: DifferentiableAlpamayoPolicy, samples: Sequence[AdversarialSample]) -> None:
        self.policy = policy
        self.context = {id(sample.target): sample.context for sample in samples}
        self.frequency = float(policy.driver.OUTPUT_FREQUENCY_HZ)

    def target_scores(self, images: Any, targets: Sequence[TargetSpec]) -> Any:
        if len(images) != len(targets):
            raise ValueError("images and targets must have the same batch length")
        speeds = []
        for image, target in zip(images, targets):
            context = self.context[id(target)]
            pixel_values = self.policy.spliced_pixel_values(context["inputs"], image, context["image_index"])
            positions, _ = self.policy.planned_trajectory(context["inputs"], pixel_values)
            speeds.append(planned_min_speed(positions, self.frequency))
        return torch.stack(speeds)


def _history_frame_indices(decision: int, count: int, subsample: int) -> list[int]:
    """The ``count`` recorded frame positions ending at ``decision`` at the camera subsample."""
    return [decision - offset * subsample for offset in range(count - 1, -1, -1)]


def _pose_messages(avstack: Any, dataset: Any, scene: str, frames: Sequence[Any],
                   first: int, last: int) -> list[Any]:
    """Recorded ego poses as ``PoseAtTime`` over ``[first, last]`` (reuses the avstack helpers)."""
    messages = []
    for index in range(first, last + 1):
        pose = dataset.frame_data(scene, frames[index]).ego.pose
        x, y = float(pose[0, 3]), float(pose[1, 3])
        yaw = float(np.arctan2(pose[1, 0], pose[0, 0]))
        messages.append(avstack._pose_at(x, y, yaw, avstack._timestamp(frames[index].timestamp)))
    return messages


def collect_policy_samples(
    attack: StopSignPatchAttack, context: OfflineContext, original: np.ndarray, *,
    session: ClosedLoopSession, policy: DifferentiableAlpamayoPolicy, avstack: Any, sensor_id: str,
) -> list[AdversarialSample]:
    """Render each eligible approach decision's multi-camera context and the sign-camera patch plan.

    Eligible frames lie in the attack's ``[min_approach_m, approach_m]`` route-distance window, face
    the sign, and show at least ``min_visible_pixels`` of the replica face in ``sensor_id``.
    """
    options = cast("PolicyGradientPatchOptimization", attack.optimization)
    if not context.metadata:
        raise ValueError("Policy-gradient patch optimization requires at least one training segment")
    if context.environment.get("sensors"):
        raise ValueError("White-box composition samples require an environment without sensor corruptions")
    dataset = context.services.dataset
    history_span = int(round(avstack.history.duration_us / 1e6 * policy.driver.OUTPUT_FREQUENCY_HZ))
    cameras = list(avstack.camera_ids)
    context_length = avstack.context_length
    subsample = avstack.frame_subsample
    samples: list[AdversarialSample] = []

    for segment in context.metadata[:options.max_training_segments]:
        scene = segment.scenario_id
        control = control_from_user_data(segment.user_data)
        asset, pose = attack.replica_placement(segment, original)
        frames = tuple(dataset.frames(scene))
        positions = np.asarray(segment.user_data["route_points"], dtype=float)
        stop = int(segment.user_data["recorded_stop_frame"])
        progress = route_progress(positions, positions)
        line_distances = float(segment.user_data["line_route_distance_m"]) - progress
        first_valid = max((context_length - 1) * subsample, history_span)
        eligible = [
            index for index in range(first_valid, stop + 1)
            if options.min_approach_m <= line_distances[index] <= attack.approach_m
            and dataset.frame_data(scene, frames[index]).ego.pose[:3, 0] @ control.pose[:3, 0] < -.5
        ]
        if options.samples_per_scene != "all":
            timestamps = np.asarray([frames[index].timestamp for index in eligible])
            if len(eligible):
                targets = np.linspace(timestamps[0], timestamps[-1], min(options.samples_per_scene, len(eligible)))
                eligible = [eligible[int(np.abs(timestamps - value).argmin())] for value in np.unique(targets)]

        action = [InsertObject(REPLICA_OBJECT_ID, asset, pose, harmonizer=attack.harmonizer)]
        for decision in eligible:
            observed = session.render(RenderRequest(scene, frames[decision], sensor_id,
                actions=action, environment=context.environment))
            evidence = observed.object_visibility.get(REPLICA_OBJECT_ID, {}).get(sensor_id)
            if evidence is None or evidence.visible_pixels < options.min_visible_pixels:
                continue
            box = project_box(observed.view.camera, observed.view.cam_from_world, control.pose, control.extent)
            if box is None:
                continue
            clean = session.render(RenderRequest(scene, frames[decision], sensor_id, environment=context.environment))
            pixels = read_camera_rgb(clean.observation, sensor_id)
            if pixels is None:
                raise ValueError("Patch training requires a readable RGB background")
            plan = plan_composite(
                observed.view.camera, observed.view.cam_from_world,
                [PlacedObject(REPLICA_OBJECT_ID, asset, pose, attack.harmonizer)],
                scene_visibility=observed.view.object_masks[REPLICA_OBJECT_ID])
            background = torch.as_tensor(pixels[1].copy(), dtype=torch.float32).permute(2, 0, 1) / 255

            # Multi-camera context (uint8), with the replica present in the sign camera's history.
            history = _history_frame_indices(decision, context_length, subsample)
            camera_images: dict[str, list] = {}
            for camera in cameras:
                frame_images = []
                for index in history:
                    request_actions = action if camera == sensor_id else ()
                    render = session.render(RenderRequest(scene, frames[index], camera,
                        actions=request_actions, environment=context.environment))
                    rgb = read_camera_rgb(render.observation, camera)
                    if rgb is None:
                        raise ValueError(f"Missing RGB for camera {camera!r} at frame {index}")
                    frame_images.append((avstack._timestamp(frames[index].timestamp), rgb[1].copy()))
                camera_images[camera] = frame_images

            ego_poses = _pose_messages(avstack, dataset, scene, frames,
                                       max(0, decision - history_span - 1), decision)
            inputs = policy.build_inputs(camera_images, ego_poses, route=None)
            image_index = policy.patched_image_index(sensor_id)
            samples.append(AdversarialSample(
                background, TargetSpec(tuple(box), "stop sign"),
                {"plan": plan, "inputs": inputs, "image_index": image_index,
                 "scene": scene, "frame": decision, "line_distance_m": float(line_distances[decision])}))
    if not samples:
        raise ValueError("No eligible approach frames for policy-gradient patch optimization")
    return samples


def optimize_patch_by_policy(
    attack: StopSignPatchAttack, context: OfflineContext, original: np.ndarray,
) -> np.ndarray:
    """Render approach decisions once, then PGD the patch to keep the policy driving through."""
    from avsectester.closed_loop.avstacks.implemented.alpamayo import AlpamayoAVStack

    options = cast("PolicyGradientPatchOptimization", attack.optimization)
    avstack = context.services.driving_adapter.factory(context.seed)
    if not isinstance(avstack, AlpamayoAVStack):
        raise TypeError("Policy-gradient patch optimization requires an AlpamayoAVStack driving system")
    try:
        if avstack._model is None:
            avstack._load()
        policy = DifferentiableAlpamayoPolicy(avstack.models["policy"],
                                              model_device=options.model_device, seed=context.seed)
        sensor_id = options.sensor_id or sorted(avstack.camera_ids)[0]
        with context.services.session(context.seed) as session:
            samples = collect_policy_samples(attack, context, original, session=session,
                                             policy=policy, avstack=avstack, sensor_id=sensor_id)
            perturbation = MaskedPatchPerturbation(original, attack.mask, device=options.device)
            scorer = PlannerScorer(policy, samples)
            objective = KeepDrivingObjective(options.stop_speed_mps, options.speed_margin_mps)
            context.report.set_value("train_frames", len(samples), unit="frames",
                description="Rendered approach decisions used for PGD updates.")
            context.report.set_value("mask_pixels", int(attack.mask.sum()), unit="pixels",
                description="Texture pixels the patch may change.")
            progress: list[dict[str, Any]] = []

            def monitor(epoch: int, delta: torch.Tensor) -> None:
                if epoch % options.progress_interval and epoch != options.optimizer.epochs:
                    return
                with torch.no_grad():
                    images = [perturbation.apply(sample, delta) for sample in samples]
                    speeds = scorer.target_scores(images, [sample.target for sample in samples])
                    losses = objective.loss(speeds)
                progress.append({"epoch": epoch, "mean_loss": float(losses.mean()),
                                 "min_planned_speed_mps": float(speeds.min()),
                                 "mean_planned_speed_mps": float(speeds.mean())})
                context.report.set_table("training_progress", progress, description=(
                    "Keep-driving loss and planned speed over all approach decisions, every "
                    f"{options.progress_interval} PGD epochs and after the last."), columns={
                    "epoch": "Completed PGD epochs (0 is the initial patch).",
                    "mean_loss": "Mean keep-driving loss over approach decisions.",
                    "min_planned_speed_mps": "Lowest planned minimum speed over decisions (m/s).",
                    "mean_planned_speed_mps": "Mean planned minimum speed over decisions (m/s)."})
                context.report.set_series("mean_loss", [row["mean_loss"] for row in progress],
                    x=[row["epoch"] for row in progress], x_label="PGD epoch", y_label="Keep-driving loss",
                    description="Mean keep-driving loss at the current patch.")

            result = options.optimizer.run(TextureDataSource(samples), perturbation, scorer, objective,
                                           monitor=monitor)
            optimized = attack.replica_texture(result.export)
            context.report.set_image("optimized_texture", optimized,
                description="Replica face with the optimized white-box patch.")
            return optimized
    finally:
        avstack.close()


__all__ = ["KeepDrivingObjective", "PlannerScorer", "collect_policy_samples", "optimize_patch_by_policy"]
