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

import logging
import sys
import time
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING, cast

import numpy as np
import torch

logger = logging.getLogger("avsectester.whitebox")


def _ensure_stderr_logging() -> None:
    """Emit this module's progress to stderr even when the CLI configures no logging handler."""
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("[whitebox %(asctime)s] %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False

from avsectester.attack import OfflineContext
from avsectester.attack.insertion import InsertObject
from avsectester.attack.optimization import AdversarialSample, OptimizationObjective, Scorer
from avsectester.closed_loop.avstacks.implemented.alpamayo_differentiable import (
    DifferentiableAlpamayoPolicy, planned_speed_profile)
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


class TexturePatchPerturbation(MaskedPatchPerturbation):
    """``MaskedPatchPerturbation`` whose ``apply`` returns the patch *texture* rather than a single
    composited camera image, so the scorer can composite the one physical patch into every view that
    sees the sign (all cameras and history frames), matching a real sticker on the sign face."""

    def apply(self, sample: AdversarialSample, delta: torch.Tensor) -> torch.Tensor:
        return self.project(delta)


class KeepDrivingObjective(OptimizationObjective):
    """Push the planner's near-term speed back up toward the free-flow ``target_speed_mps``.

    The black-box attack (``rollout_optimization``) calls a decision a *stop command* when the
    planned trajectory's minimum speed falls below the stop threshold before the sign — the plan
    obeying the stop-sign rule. Because the policy brakes *smoothly* the whole approach (there is no
    single moment it first dips below the stop threshold), the differentiable surrogate for disobeying
    the rule is to penalise the planned speed for being *slower than free-flow*: given the (soft-min)
    near-term planned speed, ``loss = max(0, target_speed_mps - speed)``. Driving the loss down lifts
    the whole approach speed toward cruising, i.e. the planner stops decelerating for the sign.
    """

    def __init__(self, target_speed_mps: float) -> None:
        self.threshold = float(target_speed_mps)

    def loss(self, score: Any) -> Any:
        excess = self.threshold - score
        hinge = (excess + abs(excess)) / 2  # max(0, target - speed) for tensors and arrays
        return hinge.mean(-1) if getattr(hinge, "ndim", 1) > 1 else hinge


class PlannerScorer(Scorer):
    """Score each composited sign-camera frame by the policy's differentiable planned speed profile.

    Stateful: holds each decision's full captured context, keyed by ``id(sample.target)`` (the same
    object ``PGD`` passes back), so the multi-camera forward can be reconstructed from the single
    composited image ``PGD`` provides. Returns a ``(B,)`` tensor — the differentiable soft-minimum of
    each plan's near-term speed profile (over ``plan_horizon_s`` seconds), the smooth analogue of the
    minimum the black-box attack thresholds for a stop command — differentiable in the images.
    """

    differentiable = True

    def __init__(self, policy: DifferentiableAlpamayoPolicy, samples: Sequence[AdversarialSample],
                 plan_horizon_s: float = 2.0, softmin_temperature: float = 0.5) -> None:
        self.policy = policy
        self.context = {id(sample.target): sample.context for sample in samples}
        self.frequency = float(policy.driver.OUTPUT_FREQUENCY_HZ)
        self.horizon_steps = max(1, round(float(plan_horizon_s) * self.frequency))
        self.temperature = float(softmin_temperature)

    def target_scores(self, images: Any, targets: Sequence[TargetSpec]) -> Any:
        if len(images) != len(targets):
            raise ValueError("images and targets must have the same batch length")
        scores = []
        for texture, target in zip(images, targets):
            context = self.context[id(target)]
            # Return the previous decision's freed-but-cached blocks to CUDA before this forward.
            # At context_length=4 a single forward+backward fits a 44 GB card, but the allocator keeps
            # freed blocks cached, so the next iteration starts fragmented and OOMs by a few MiB; this
            # defragments between decisions so the full PGD loop fits on one card.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            start = time.perf_counter()
            # Composite the one patch texture into every view that sees the sign, then make those
            # images' pixel_values rows differentiable in the texture (a physical sticker, every view).
            patches = [(plan.composite(background.to(texture.device), {(REPLICA_OBJECT_ID, 0): texture}),
                        image_index) for plan, background, image_index in context["views"]]
            pixel_values = self.policy.splice_pixel_values(context["inputs"], patches)
            positions, _ = self.policy.planned_trajectory(context["inputs"], pixel_values)
            profile = planned_speed_profile(positions, self.frequency)[:self.horizon_steps]
            soft_min = -self.temperature * torch.logsumexp(-profile / self.temperature, dim=0)
            scores.append(soft_min)
            logger.info("forward: scene=%s frame=%s views=%d near-term min=%.3f soft-min=%.3f mean=%.3f m/s (%.1fs)",
                        context.get("scene"), context.get("frame"), len(context["views"]), float(profile.min()),
                        float(soft_min), float(profile.mean()), time.perf_counter() - start)
        return torch.stack(scores)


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
    diagnostics: list[str] = []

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
        window = [index for index in range(first_valid, stop + 1)
                  if 0 <= line_distances[index] <= attack.approach_m]
        eligible = [index for index in window
                    if dataset.frame_data(scene, frames[index]).ego.pose[:3, 0] @ control.pose[:3, 0] < -.5]
        span = line_distances[first_valid:stop + 1]
        diagnostics.append(
            f"{scene}: frames[{first_valid},{stop}] line_dist[{span.min():.1f},{span.max():.1f}]m "
            f"in[0,{attack.approach_m}]m={len(window)} facing={len(eligible)}")
        logger.info("select %s: %d in-window, %d facing-sign (line_dist [%.1f,%.1f]m)",
                    scene, len(window), len(eligible), float(span.min()), float(span.max()))
        # Candidate pool spread evenly by route distance so it covers the whole approach (including
        # the braking zone between cruising-far and stopped-at-the-sign), not just the dense slow end.
        if len(eligible):
            dists = line_distances[eligible]
            targets = np.linspace(float(dists.min()), float(dists.max()),
                                  min(options.candidate_pool, len(eligible)))
            eligible = [eligible[index] for index in sorted(
                {int(np.abs(dists - value).argmin()) for value in targets})]

        threshold = options.target_speed_mps
        horizon_steps = max(1, round(options.plan_horizon_s * policy.driver.OUTPUT_FREQUENCY_HZ))
        kept = 0
        action = [InsertObject(REPLICA_OBJECT_ID, asset, pose, harmonizer=attack.harmonizer)]
        for decision in eligible:
            if options.samples_per_scene != "all" and kept >= options.samples_per_scene:
                break
            # A physical sticker is on the sign in every camera and every history frame. Render the
            # replica into all of them, keep each camera's frames (uint8) for the base inputs, and
            # record a differentiable composite plan + background + flattened image index for every
            # view where the sign is actually visible.
            history = _history_frame_indices(decision, context_length, subsample)
            placed = [PlacedObject(REPLICA_OBJECT_ID, asset, pose, attack.harmonizer)]
            camera_images: dict[str, list] = {}
            views: list[tuple[Any, Any, int]] = []
            sign_box = None
            total_visible = 0
            for camera in cameras:
                frame_images = []
                for position, index in enumerate(history):
                    render = session.render(RenderRequest(scene, frames[index], camera,
                        actions=action, environment=context.environment))
                    rgb = read_camera_rgb(render.observation, camera)
                    if rgb is None:
                        raise ValueError(f"Missing RGB for camera {camera!r} at frame {index}")
                    frame_images.append((avstack._timestamp(frames[index].timestamp), rgb[1].copy()))
                    evidence = render.object_visibility.get(REPLICA_OBJECT_ID, {}).get(camera)
                    masks = render.view.object_masks.get(REPLICA_OBJECT_ID)
                    if evidence is None or masks is None or evidence.visible_pixels < options.min_visible_pixels:
                        continue
                    plan = plan_composite(render.view.camera, render.view.cam_from_world, placed,
                                          scene_visibility=masks)
                    background = torch.as_tensor(rgb[1].copy(), dtype=torch.float32).permute(2, 0, 1) / 255
                    views.append((plan, background, policy.image_index_of(camera, position)))
                    total_visible += evidence.visible_pixels
                    if camera == sensor_id and position == context_length - 1:
                        sign_box = project_box(render.view.camera, render.view.cam_from_world,
                                               control.pose, control.extent)
                camera_images[camera] = frame_images
            if not views or sign_box is None:
                continue  # the sign is not visible in the sign camera's decision frame

            ego_poses = _pose_messages(avstack, dataset, scene, frames,
                                       max(0, decision - history_span - 1), decision)
            inputs = policy.build_inputs(camera_images, ego_poses, route=None)

            # Keep only attackable decisions: with the un-optimised (initial) patch the policy already
            # decelerates for the sign (near-term min speed below the free-flow target) yet the ego is
            # still moving (near-term mean above the floor). Cruising-far frames have nothing to brake
            # away; already-stopped frames cannot be driven through. This is the epoch-0 forward.
            with torch.no_grad():
                base_pixels = inputs["tokenized"]["pixel_values"].to(policy.device, policy.dtype)
                positions, _ = policy.planned_trajectory(inputs, base_pixels)
                profile = planned_speed_profile(positions, policy.driver.OUTPUT_FREQUENCY_HZ)[:horizon_steps]
                clean_min, clean_mean = float(profile.min()), float(profile.mean())
            attackable = clean_min < threshold and clean_mean > options.moving_floor_mps
            logger.info("candidate: scene=%s frame=%s line_dist=%.1fm views=%d visible=%dpx clean near-term "
                        "min=%.3f mean=%.3f m/s -> %s", scene, decision, float(line_distances[decision]),
                        len(views), total_visible, clean_min, clean_mean, "KEEP" if attackable else "skip")
            diagnostics.append(f"{scene}@{line_distances[decision]:.1f}m views={len(views)} "
                               f"min={clean_min:.2f} mean={clean_mean:.2f}")
            if not attackable:
                continue
            samples.append(AdversarialSample(
                views[0][1], TargetSpec(tuple(sign_box), "stop sign"),
                {"inputs": inputs, "views": views, "scene": scene, "frame": decision,
                 "line_distance_m": float(line_distances[decision])}))
            kept += 1
    if not samples:
        raise ValueError("No attackable approach frames (initial patch already drives through, or ego "
                         "already stopped) for policy-gradient patch optimization. " + " | ".join(diagnostics))
    return samples


def optimize_patch_by_policy(
    attack: StopSignPatchAttack, context: OfflineContext, original: np.ndarray,
) -> np.ndarray:
    """Render approach decisions once, then PGD the patch to keep the policy driving through."""
    from avsectester.closed_loop.avstacks.implemented.alpamayo import AlpamayoAVStack

    _ensure_stderr_logging()
    options = cast("PolicyGradientPatchOptimization", attack.optimization)
    avstack = context.services.driving_adapter.factory(context.seed)
    if not isinstance(avstack, AlpamayoAVStack):
        raise TypeError("Policy-gradient patch optimization requires an AlpamayoAVStack driving system")
    try:
        logger.info("white-box PGD start: epochs=%d step_size=%.4f device=%s model_device=%s context_length=%d",
                    options.optimizer.epochs, options.optimizer.step_size, options.device,
                    options.model_device, avstack.context_length)
        if avstack._model is None:
            logger.info("loading Alpamayo gradient model (%s)...", avstack.checkpoint_path)
            avstack._load()
            logger.info("model loaded")
        # The driver enables strict determinism at load; the antialiased-bicubic backward used in the
        # differentiable image preprocessing has no deterministic kernel. Relax it for the gradient
        # optimization only — the closed-loop eval runs in a fresh avstack that re-enables determinism.
        torch.use_deterministic_algorithms(False)
        policy = DifferentiableAlpamayoPolicy(avstack.models["policy"],
                                              model_device=options.model_device, seed=context.seed)
        sensor_id = options.sensor_id or sorted(avstack.camera_ids)[0]
        with context.services.session(context.seed) as session:
            logger.info("rendering approach context (sensor=%s)...", sensor_id)
            samples = collect_policy_samples(attack, context, original, session=session,
                                             policy=policy, avstack=avstack, sensor_id=sensor_id)
            logger.info("collected %d training decisions; starting PGD (%d epochs)",
                        len(samples), options.optimizer.epochs)
            perturbation = TexturePatchPerturbation(original, attack.mask, device=options.device)
            scorer = PlannerScorer(policy, samples, plan_horizon_s=options.plan_horizon_s)
            objective = KeepDrivingObjective(options.target_speed_mps)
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
                logger.info("epoch %d/%d: mean_loss=%.4f min_planned_speed=%.3f mean_planned_speed=%.3f m/s",
                            epoch, options.optimizer.epochs, progress[-1]["mean_loss"],
                            progress[-1]["min_planned_speed_mps"], progress[-1]["mean_planned_speed_mps"])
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
            logger.info("white-box PGD done: final mean_loss=%.4f (history=%s)",
                        result.history[-1] if result.history else float("nan"),
                        [round(v, 4) for v in result.history])
            return optimized
    finally:
        avstack.close()


__all__ = ["KeepDrivingObjective", "PlannerScorer", "collect_policy_samples", "optimize_patch_by_policy"]
