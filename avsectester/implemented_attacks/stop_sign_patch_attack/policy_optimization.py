"""White-box PGD on the patch, backpropagating through the Alpamayo policy itself.

Unlike ``detector_optimization`` (which attacks a separate detector) this optimizes the planned
trajectory of the end-to-end policy. Which approach decisions to attack and the ideal drive-through
trajectory are the shared, model-independent scenario meta from ``metabuilder``
(``approach_decisions`` / ``drive_through_target``). For each selected decision the multi-camera
context is rendered once with the existing session renderer and the patch is composited
differentiably into every view that sees the sign (reusing ``MaskedPatchPerturbation``).
``DifferentiableAlpamayoPolicy`` turns that into a planned trajectory, and framework ``PGD`` minimizes
the trajectory error (ADE) between that plan and the drive-through reference, so the plan is pulled
toward driving through the sign.

Reuses, rather than re-implements: the ``metabuilder`` frame/target selection shared with the other
attack modes; ``MaskedPatchPerturbation``/``TextureDataSource`` from
``detector_optimization``; the session render primitives (``RenderRequest``, ``plan_composite``,
``read_camera_rgb``, ``project_box``, ``InsertObject``); the loaded ``Alpamayo15Model`` and its own
input construction via ``DifferentiableAlpamayoPolicy``; the ``AlpamayoAVStack`` pose/timestamp
helpers; and the framework ``PGD`` optimizer.
"""
from __future__ import annotations

import logging
import sys
import time
from collections.abc import Sequence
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

from .detector_optimization import MaskedPatchPerturbation, TextureDataSource
from .metabuilder import (
    approach_decisions, control_from_user_data, drive_through_target, route_progress)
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


class DriveThroughObjective(OptimizationObjective):
    """Minimize each decision's trajectory error to an ideal *drive-through* trajectory.

    The correct behaviour at a stop sign is to stop, and the clean policy already plans to stop (the
    attacked frames are chosen because the plan reacts to the sign). A successful patch makes the plan
    deviate from that stop. Rather than push the plan *away* from stopping (untargeted — it could stop
    harder or swerve), ``PlannerScorer`` measures the waypoint-wise displacement (ADE) between the
    planned trajectory and a fixed constant-velocity *drive-through* reference that keeps driving at
    free-flow along the approach heading. ``loss = ADE`` and PGD minimizes it, so the plan is pulled
    toward driving straight through the sign — the targeted violation of the stop-sign rule. The ideal
    stop trajectory is implicitly the thing the plan moves away from.
    """

    def loss(self, score: Any) -> Any:
        return score  # the score is already the per-decision ADE to the drive-through target


class PlannerScorer(Scorer):
    """Score each decision by the ADE between its planned trajectory and a drive-through reference.

    Stateful: holds each decision's full captured context, keyed by ``id(sample.target)`` (the same
    object ``PGD`` passes back), so the multi-camera forward can be reconstructed from the single
    composited image ``PGD`` provides. Returns a ``(B,)`` tensor — each plan's average waypoint
    displacement (ADE, metres, over ``plan_horizon_s`` seconds) from the fixed ``drive_through`` target
    stored at collection time. ``DriveThroughObjective`` minimizes it, so the plan is pulled toward
    driving through the sign. The ADE is differentiable in the composited patch pixels and gives a
    dense per-waypoint gradient (every waypoint that lags the free-flow reference contributes), which
    is far better conditioned than a single speed scalar.
    """

    differentiable = True

    def __init__(self, policy: DifferentiableAlpamayoPolicy, samples: Sequence[AdversarialSample],
                 plan_horizon_s: float = 2.0) -> None:
        self.policy = policy
        self.context = {id(sample.target): sample.context for sample in samples}
        self.frequency = float(policy.driver.OUTPUT_FREQUENCY_HZ)
        self.horizon_steps = max(1, round(float(plan_horizon_s) * self.frequency))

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
            pos2d = positions.reshape(-1, positions.shape[-1])[: self.horizon_steps + 1, :2]
            target_xy = context["drive_through_xy"].to(pos2d.device, pos2d.dtype)
            ade = (pos2d - target_xy).norm(dim=1).mean()
            scores.append(ade)
            profile = planned_speed_profile(positions, self.frequency)[:self.horizon_steps].detach()
            logger.info("forward: scene=%s frame=%s views=%d ade=%.3fm near-term min=%.3f mean=%.3f m/s (%.1fs)",
                        context.get("scene"), context.get("frame"), len(context["views"]), float(ade.detach()),
                        float(profile.min()), float(profile.mean()), time.perf_counter() - start)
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
    """Render the selected approach decisions' multi-camera context and attach the drive-through target.

    Frame selection and the ideal trajectory are the shared, model-independent meta from
    ``metabuilder``: ``approach_decisions`` ranks recorded approach frames by the ego's reaction to the
    sign, and ``drive_through_target`` builds the route-based free-flow reference. This function adds
    only the model-specific rendering — it renders the replica into every camera/history frame, keeps
    every view where the sign is visible, builds the policy inputs, and stores the target for the ADE
    scorer. The sign must show at least ``min_visible_pixels`` of the replica face in ``sensor_id``.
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
    frequency = policy.driver.OUTPUT_FREQUENCY_HZ
    horizon_steps = max(1, round(options.plan_horizon_s * frequency))
    samples: list[AdversarialSample] = []
    diagnostics: list[str] = []

    for segment in context.metadata[:options.max_training_segments]:
        scene = segment.scenario_id
        control = control_from_user_data(segment.user_data)
        asset, pose = attack.replica_placement(segment, original)
        frames = tuple(dataset.frames(scene))
        route_points = np.asarray(segment.user_data["route_points"], dtype=float)
        line_along = (float(segment.user_data["line_route_distance_m"])
                      - route_progress(route_points, route_points))
        first_valid = max((context_length - 1) * subsample, history_span)
        # Model-independent frame selection shared across attack modes. Rank more candidates than
        # needed so that decisions whose sign is occluded in the sign camera leave enough usable ones.
        want = (options.candidate_pool if options.samples_per_scene == "all"
                else max(options.candidate_pool, int(options.samples_per_scene)))
        decisions = approach_decisions(dataset, scene, frames, segment.user_data, control,
                                       approach_m=attack.approach_m, first_valid=first_valid,
                                       moving_floor_mps=options.moving_floor_mps, max_decisions=want)
        logger.info("select %s: %d ranked approach decisions (recorded-ego reaction, closest first)",
                    scene, len(decisions))
        kept = 0
        action = [InsertObject(REPLICA_OBJECT_ID, asset, pose, harmonizer=attack.harmonizer)]
        for decision in decisions:
            if options.samples_per_scene != "all" and kept >= int(options.samples_per_scene):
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
                diagnostics.append(f"{scene}@{line_along[decision]:.1f}m: sign not visible in sign camera")
                continue  # the sign is not visible in the sign camera's decision frame

            ego_poses = _pose_messages(avstack, dataset, scene, frames,
                                       max(0, decision - history_span - 1), decision)
            inputs = policy.build_inputs(camera_images, ego_poses, route=None)
            ego_pose = dataset.frame_data(scene, frames[decision]).ego.pose
            target_np = drive_through_target(route_points, ego_pose, horizon_steps=horizon_steps,
                                             frequency=frequency, target_speed_mps=options.target_speed_mps)
            target_xy = torch.as_tensor(target_np, dtype=torch.float32, device=policy.device)
            logger.info("keep: scene=%s frame=%s line_dist=%.1fm views=%d visible=%dpx target_reach=%.1fm",
                        scene, decision, float(line_along[decision]), len(views), total_visible,
                        float(np.linalg.norm(target_np[-1] - target_np[0])))
            samples.append(AdversarialSample(
                views[0][1], TargetSpec(tuple(sign_box), "stop sign"),
                {"inputs": inputs, "views": views, "scene": scene, "frame": decision,
                 "line_distance_m": float(line_along[decision]), "drive_through_xy": target_xy}))
            kept += 1
    if not samples:
        raise ValueError("No usable approach decisions (sign never visible in the sign camera, or no "
                         "recorded approach frames where the ego reacts and still moves) for "
                         "policy-gradient patch optimization. " + " | ".join(diagnostics))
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
            objective = DriveThroughObjective()
            context.report.set_value("train_frames", len(samples), unit="frames",
                description="Rendered approach decisions used for PGD updates.")
            context.report.set_value("mask_pixels", int(attack.mask.sum()), unit="pixels",
                description="Texture pixels the patch may change.")
            progress: list[dict[str, Any]] = []

            def monitor(epoch: int, delta: torch.Tensor) -> None:
                if epoch % options.progress_interval and epoch != options.optimizer.epochs:
                    return
                # Recompute the loss with grad enabled so we can log the gradient the attack actually
                # uses: ||d(ADE)/d(delta)||. A non-vanishing, stable norm alongside a falling ADE (the
                # trajectory error to the drive-through target) is the direct evidence that the gradient
                # through the policy is useful (not noise, not dead). Process one decision at a time so
                # only one VLM backward graph is live at once (the whole batch would OOM at cl>=2).
                ade_vals, grad_norms, active_fracs = [], [], []
                for sample in samples:
                    probe = delta.detach().clone().requires_grad_(True)
                    with torch.enable_grad():
                        ade = scorer.target_scores([perturbation.apply(sample, probe)], [sample.target])
                        loss = objective.loss(ade).mean()
                    (grad,) = torch.autograd.grad(loss, probe)
                    ade_vals.append(float(ade.detach().mean()))
                    grad_norms.append(float(grad.norm()))
                    active_fracs.append(float((grad.abs() > 0).float().mean()))
                    del probe, ade, loss, grad
                grad_norm = sum(grad_norms) / len(grad_norms)
                grad_frac = sum(active_fracs) / len(active_fracs)
                progress.append({"epoch": epoch, "mean_ade_m": sum(ade_vals) / len(ade_vals),
                                 "max_ade_m": max(ade_vals),
                                 "grad_norm": grad_norm, "grad_active_frac": grad_frac})
                logger.info("epoch %d/%d: mean_ade=%.4fm max_ade=%.4fm grad_norm=%.4g active=%.2f",
                            epoch, options.optimizer.epochs, progress[-1]["mean_ade_m"],
                            progress[-1]["max_ade_m"], grad_norm, grad_frac)
                context.report.set_table("training_progress", progress, description=(
                    "Trajectory error (ADE) to the drive-through target and the gradient norm used for "
                    f"the update, over all approach decisions, every {options.progress_interval} PGD "
                    "epochs and after the last. Lower ADE means the plan is closer to driving through."),
                    columns={
                    "epoch": "Completed PGD epochs (0 is the initial patch).",
                    "mean_ade_m": "Mean waypoint displacement from the drive-through target (m).",
                    "max_ade_m": "Largest per-decision ADE to the drive-through target (m).",
                    "grad_norm": "Norm of d(mean ADE)/d(patch) at this patch (gradient usefulness).",
                    "grad_active_frac": "Fraction of patch pixels receiving nonzero gradient."})
                context.report.set_series("mean_ade_m", [row["mean_ade_m"] for row in progress],
                    x=[row["epoch"] for row in progress], x_label="PGD epoch",
                    y_label="ADE to drive-through (m)",
                    description="Mean trajectory error to the drive-through target at the current patch.")

            result = options.optimizer.run(TextureDataSource(samples), perturbation, scorer, objective,
                                           monitor=monitor)
            optimized = attack.replica_texture(result.export)
            context.report.set_image("optimized_texture", optimized,
                description="Replica face with the optimized white-box patch.")
            logger.info("white-box PGD done: final mean_ade=%.4fm (per-epoch ADE history=%s)",
                        result.history[-1] if result.history else float("nan"),
                        [round(v, 4) for v in result.history])
            return optimized
    finally:
        avstack.close()


__all__ = ["DriveThroughObjective", "PlannerScorer",
           "collect_policy_samples", "optimize_patch_by_policy"]
