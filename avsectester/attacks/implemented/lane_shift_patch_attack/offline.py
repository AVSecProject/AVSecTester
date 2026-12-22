"""Optimize one lane texture through the bound openpilot plan scorer.

Each training segment supplies its own ``WorldPoseTarget``. A one decision rollout
records the model input at each chosen attack frame. The differentiable compositor
reproduces every visible patch image before its edit reaches ``session.score``. The
lateral shift is measured against the plan with the patch removed from those images.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from avsectester.attacks import OfflineContext
from avsectester.attacks.insertion import InsertObject
from avsectester.attacks.optimization import (
    AdversarialSample, DataSource, OptimizationObjective, Perturbation, PGD, Scorer,
)
from avsectester.data_types import read_camera_rgb
from avsectester.execution.services import ClosedLoopSession, RenderRequest
from avsectester.rendering import PlacedObject, plan_composite
from avsectester.segments import ScenarioSegment
from avsectester.validation import require_positive_integer, timestamp_to_microseconds

from .assets import ROAD_PATCH_ID, road_patch_asset

if TYPE_CHECKING:
    import torch
    from .attack import LaneShiftPatchAttack


@dataclass(frozen=True)
class LanePatchOptimization:
    """PGD settings for a grayscale road patch.

    ``gradient_frames`` controls how many recent camera frames retain image
    gradients. Every visible frame still contributes to the scorer's forward pass.
    """

    optimizer: PGD
    device: str = "cpu"
    texture_rows: int = 192
    texture_columns: int = 120
    min_visible_pixels: int = 100
    gray_min: float = .08
    gray_max: float = .50
    gradient_frames: int = 2
    progress_interval: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.optimizer, PGD):
            raise TypeError("LanePatchOptimization.optimizer must be PGD")
        for name in ("texture_rows", "texture_columns", "min_visible_pixels", "gradient_frames",
                     "progress_interval"):
            require_positive_integer(getattr(self, name), name)
        if not isinstance(self.device, str) or not self.device:
            raise ValueError("device must be a nonempty string")
        if not 0 <= self.gray_min < self.gray_max <= 1:
            raise ValueError("grayscale bounds must satisfy 0 <= gray_min < gray_max <= 1")


@dataclass(frozen=True)
class _PatchSite:
    camera_id: str
    capture_time_s: float
    image_index: int
    plan: Any
    background_chw: Any
    baseline_chw: Any
    visible_pixels: int

    def clean_edit(self) -> Any:
        """Return the edit that removes the patch from this model input image."""
        from avsectester.closed_loop.avstacks.implemented.openpilot.scoring import (
            OpenpilotImageEdit,
        )

        return OpenpilotImageEdit(self.image_index, self.background_chw, self.baseline_chw)


@dataclass(frozen=True)
class _PlanTarget:
    model_target: Any
    sites: tuple[_PatchSite, ...]
    clean_lateral_m: float
    scenario_id: str
    decision_frame: int


class _GrayscaleTexture(Perturbation):
    """Optimize one grayscale channel and export an opaque RGBA road texture."""

    def __init__(self, options: LanePatchOptimization) -> None:
        self.options = options

    def init(self) -> torch.Tensor:
        import torch

        options = self.options
        generator = torch.Generator().manual_seed(options.optimizer.seed)
        coarse = torch.rand(
            1, max(1, options.texture_rows // 16), max(1, options.texture_columns // 16),
            generator=generator,
        )
        field = torch.nn.functional.interpolate(
            coarse[None], size=(options.texture_rows, options.texture_columns),
            mode="bilinear", align_corners=False,
        )[0]
        return self.project(
            (options.gray_min + (options.gray_max - options.gray_min) * field)
            .to(options.device)
        ).requires_grad_(True)

    def apply(self, sample: AdversarialSample, delta: torch.Tensor) -> torch.Tensor:
        return self.project(delta).expand(3, -1, -1)

    def project(self, delta: torch.Tensor) -> torch.Tensor:
        return delta.clamp(self.options.gray_min, self.options.gray_max)

    def export(self, delta: torch.Tensor) -> np.ndarray:
        import torch

        gray = (self.project(delta).detach() * 255).round().to(torch.uint8)
        rgb = gray.expand(3, -1, -1).permute(1, 2, 0).cpu().numpy()
        alpha = np.full((*rgb.shape[:2], 1), 255, dtype=np.uint8)
        return np.concatenate((rgb, alpha), axis=2)


class _Samples(DataSource):
    def __init__(self, samples: Sequence[AdversarialSample]) -> None:
        self.samples = tuple(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> AdversarialSample:
        return self.samples[index]


class _IdentityObjective(OptimizationObjective):
    def loss(self, score: torch.Tensor) -> torch.Tensor:
        return score


class _PlanScorer(Scorer):
    """Turn edited camera histories into lateral plan displacement losses."""

    differentiable = True

    def __init__(self, session: ClosedLoopSession, attack: LaneShiftPatchAttack) -> None:
        self.session = session
        self.attack = attack
        self.lane = attack.target_output == "lane"

    def plan_positions(
        self, images: torch.Tensor, targets: Sequence[_PlanTarget],
    ) -> torch.Tensor:
        import torch

        from avsectester.closed_loop.avstacks.implemented.openpilot.scoring import (
            OPENPILOT_LANE_SCORER_ID, OPENPILOT_PLAN_SCORER_ID, OpenpilotImageEdit,
        )

        if images.ndim != 4 or images.shape[0] != len(targets):
            raise ValueError("One CHW texture is required per plan target")
        edits = tuple(tuple(
            OpenpilotImageEdit(
                site.image_index,
                site.plan.composite(
                    site.background_chw.to(texture.device),
                    {(ROAD_PATCH_ID, 0): texture},
                ),
                site.baseline_chw.to(texture.device),
            )
            for site in target.sites
        ) for texture, target in zip(images, targets))
        scorer_id = OPENPILOT_LANE_SCORER_ID if self.lane else OPENPILOT_PLAN_SCORER_ID
        result = self.session.score(
            scorer_id, edits,
            tuple(target.model_target for target in targets),
            require_grad=torch.is_grad_enabled() and images.requires_grad,
        )
        positions = result.value
        expected = (len(targets), 33) if self.lane else (len(targets), 33, 3)
        if not torch.is_tensor(positions) or positions.shape != expected:
            raise ValueError("Openpilot scorer returned an unexpected output shape")
        return positions

    def target_scores(
        self, images: torch.Tensor, targets: Sequence[_PlanTarget],
    ) -> torch.Tensor:
        import torch

        positions = self.plan_positions(images, targets)
        low, high = self.attack.target_points
        sign = 1 if self.attack.direction == "right" else -1
        window = positions[:, low:high] if self.lane else positions[:, low:high, 1]
        lateral = window.mean(dim=1)
        clean = torch.as_tensor(
            [target.clean_lateral_m for target in targets],
            dtype=lateral.dtype, device=lateral.device,
        )
        return torch.relu(self.attack.shift_m - sign * (lateral - clean))


def attack_frame_positions(
    start: int, stop: int, count: int, approach_fraction: float,
) -> tuple[int, ...]:
    """Choose frames inside the selected window before its later approach."""
    high = min(int(round(start + approach_fraction * (stop - start))), stop - 1)
    if high <= start:
        return (start,)
    return tuple(sorted({int(round(value)) for value in np.linspace(start, high, count)}))


def _sites(
    session: ClosedLoopSession, context: OfflineContext, attack: LaneShiftPatchAttack,
    segment: ScenarioSegment, origin: Any, model_target: Any, initial: np.ndarray,
    rows: list[dict[str, Any]],
) -> tuple[_PatchSite, ...]:
    """Reproduce every visible model selected image at eight bit precision."""
    import torch

    frames = tuple(context.services.dataset.frames(segment.scenario_id))
    by_time = {timestamp_to_microseconds(frame.timestamp): frame for frame in frames}
    if len(by_time) != len(frames):
        raise ValueError("Dataset frame timestamps must be unique to one microsecond")
    # The model clock starts at this replay's origin. Dataset frames retain source time.
    origin_us = timestamp_to_microseconds(origin.timestamp)
    pose = attack.patch_pose(segment)
    asset = road_patch_asset(initial, length_m=attack.length_m, width_m=attack.width_m)
    action = InsertObject(
        ROAD_PATCH_ID, asset, pose, harmonizer=attack.harmonizer, obstacle=False,
    )
    placed = PlacedObject(ROAD_PATCH_ID, asset, pose, attack.harmonizer)
    initial_chw = torch.as_tensor(initial[..., :3].copy()).permute(2, 0, 1).float() / 255
    sites = []
    for selected in model_target.selected_images:
        capture_us = origin_us + timestamp_to_microseconds(selected.capture_time_s)
        frame = by_time.get(capture_us)
        if frame is None:
            raise ValueError(
                f"No dataset frame matches openpilot image {selected.image_index} "
                f"at {selected.capture_time_s} s"
            )
        row: dict[str, Any] = {
            "scenario_id": segment.scenario_id, "decision_frame": origin.position,
            "dataset_frame": frame.position, "image_index": selected.image_index,
            "camera_id": selected.camera_id, "capture_time_s": selected.capture_time_s,
            "visible_pixels": 0, "uint8_max_difference": None,
            "uint8_changed_pixels": None, "status": "invisible",
        }
        rendered = session.render(RenderRequest(
            segment.scenario_id, frame, selected.camera_id,
            actions=(action,), environment=context.environment,
        ))
        mask = rendered.view.object_masks.get(ROAD_PATCH_ID)
        visibility = rendered.object_visibility.get(ROAD_PATCH_ID, {}).get(selected.camera_id)
        count = (
            int(visibility.visible_pixels) if visibility is not None
            else 0 if mask is None else int(np.asarray(mask).sum())
        )
        row["visible_pixels"] = count
        if mask is None or count == 0:
            rows.append(row)
            continue
        view = rendered.view
        if view.camera is None or view.cam_from_world is None:
            raise ValueError("Rendered openpilot camera lacks geometry")
        plan = plan_composite(
            view.camera, view.cam_from_world, (placed,), scene_visibility=mask,
        )
        if not plan.visible_mask.any():
            rows.append(row)
            continue
        clean = session.render(RenderRequest(
            segment.scenario_id, frame, selected.camera_id,
            environment=context.environment,
        ))
        rgb = read_camera_rgb(clean.observation, selected.camera_id)
        if rgb is None:
            raise ValueError("Openpilot camera has no unaltered RGB pixels")
        background = torch.as_tensor(rgb[1].copy()).permute(2, 0, 1).float() / 255
        with torch.no_grad():
            baseline = plan.composite(
                background, {(ROAD_PATCH_ID, 0): initial_chw},
            )
            proposed = np.rint(baseline.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        actual = np.asarray(selected.image_hwc)
        if actual.dtype != np.uint8 or actual.shape != proposed.shape:
            raise ValueError("Selected openpilot image has the wrong RGB shape or type")
        difference = np.abs(proposed.astype(np.int16) - actual.astype(np.int16))
        largest = int(difference.max())
        row["uint8_max_difference"] = largest
        row["uint8_changed_pixels"] = int(np.count_nonzero(np.any(difference != 0, axis=2)))
        row["status"] = "matched" if largest == 0 else "pixel_mismatch"
        rows.append(row)
        if largest:
            raise ValueError(
                f"Openpilot input image {selected.image_index} differs from patch composite "
                f"at frame {frame.position} by {largest} uint8 levels across "
                f"{row['uint8_changed_pixels']} pixels"
            )
        sites.append(_PatchSite(
            selected.camera_id, selected.capture_time_s, selected.image_index,
            plan, background, baseline, count,
        ))
    return tuple(sites)


def _clean_lateral(
    session: ClosedLoopSession, model_target: Any, sites: Sequence[_PatchSite],
    attack: LaneShiftPatchAttack,
) -> float:
    """Return the mean clean lateral (plan or lane) with the patch removed from every image."""
    from avsectester.closed_loop.avstacks.implemented.openpilot.scoring import (
        OPENPILOT_LANE_SCORER_ID, OPENPILOT_PLAN_SCORER_ID,
    )

    lane = attack.target_output == "lane"
    scorer_id = OPENPILOT_LANE_SCORER_ID if lane else OPENPILOT_PLAN_SCORER_ID
    edits = (tuple(site.clean_edit() for site in sites),)
    path = session.score(scorer_id, edits, (model_target,)).value
    expected = (1, 33) if lane else (1, 33, 3)
    if getattr(path, "shape", None) != expected:
        raise ValueError("Clean openpilot scorer returned an unexpected output shape")
    low, high = attack.target_points
    window = path[0, low:high] if lane else path[0, low:high, 1]
    return float(window.mean())


def _scores(
    samples: Sequence[AdversarialSample], scorer: _PlanScorer,
    texture: torch.Tensor, batch_size: int,
) -> np.ndarray:
    import torch

    scores = []
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            batch = samples[start:start + batch_size]
            images = torch.stack([texture for _ in batch])
            scores.extend(
                scorer.target_scores(images, [sample.target for sample in batch])
                .cpu().numpy().tolist()
            )
    return np.asarray(scores, dtype=float)


def _gradients(
    samples: Sequence[AdversarialSample], scorer: _PlanScorer, perturbation: _GrayscaleTexture,
) -> list[dict[str, Any]]:
    import torch

    rows = []
    for sample in samples:
        target = sample.target
        active = set(target.model_target.gradient_image_indices)
        for site in target.sites:
            norm = None
            if site.image_index in active:
                texture = perturbation.init()
                one_site = replace(target, sites=(site,))
                positions = scorer.plan_positions(
                    perturbation.apply(sample, texture)[None], (one_site,),
                )
                objective = positions[0] if scorer.lane else positions[0, :, 1]
                gradient = torch.autograd.grad(
                    objective.sum(), texture, allow_unused=True,
                )[0]
                norm = None if gradient is None else float(torch.linalg.vector_norm(gradient))
                if norm is None or not math.isfinite(norm) or norm <= 0:
                    raise RuntimeError(
                        f"No finite nonzero patch gradient at {target.scenario_id} "
                        f"frame {target.decision_frame} image {site.image_index}"
                    )
            rows.append({
                "scenario_id": target.scenario_id, "decision_frame": target.decision_frame,
                "camera_id": site.camera_id, "image_index": site.image_index,
                "capture_time_s": site.capture_time_s,
                "visible_pixels": site.visible_pixels,
                "gradient_enabled": site.image_index in active,
                "gradient_norm": norm,
            })
    return rows


def optimize_patch(
    attack: LaneShiftPatchAttack, context: OfflineContext,
) -> dict[str, np.ndarray]:
    """Train a shared texture across every supplied segment through ``session.score``."""
    import torch

    from avsectester.closed_loop.avstacks.implemented.openpilot.scoring import (
        OPENPILOT_LANE_SCORER_ID, OPENPILOT_PLAN_SCORER_ID, openpilot_plan_target,
    )

    scorer_id = OPENPILOT_LANE_SCORER_ID if attack.target_output == "lane" else OPENPILOT_PLAN_SCORER_ID
    options = attack.optimization
    if not isinstance(options, LanePatchOptimization):
        raise TypeError("Lane patch optimization requires LanePatchOptimization")
    if not context.segments:
        raise ValueError("Lane patch optimization requires training segments")
    if context.environment.get("sensors"):
        raise ValueError("Lane patch composition requires no sensor corruptions")
    adapter = context.services.driving_adapter
    if adapter is None or scorer_id not in adapter.scorer_bindings:
        raise ValueError("Lane patch optimization requires the openpilot scorer")
    initial = np.full((options.texture_rows, options.texture_columns, 4), 128, dtype=np.uint8)
    initial[..., 3] = 255
    perturbation = _GrayscaleTexture(options)
    samples: list[AdversarialSample] = []
    site_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    gradient_rows: list[dict[str, Any]] = []
    progress_rows: list[dict[str, Any]] = []

    def write_tables() -> None:
        context.report.set_table(
            "lane_patch_sites", site_rows,
            description="Visibility and pixel alignment at model input frames.",
        )
        context.report.set_table("lane_patch_training", sample_rows,
                                 description="Selected decisions from all training segments.")
        context.report.set_table("lane_patch_gradients", gradient_rows,
                                 description="Texture gradients on recent visible model frames.")
        context.report.set_table("lane_patch_progress", progress_rows,
                                 description="Plan displacement hinge loss during PGD.")

    try:
        with context.services.session(context.seed) as session:
            scorer = _PlanScorer(session, attack)
            for segment in context.segments:
                attack.patch_pose(segment)
                frames = tuple(context.services.dataset.frames(segment.scenario_id))
                for index in attack_frame_positions(
                    segment.start.position, segment.stop.position,
                    attack.attack_frame_count, attack.approach_fraction,
                ):
                    decision = session.first_decision(
                        segment, frames[index], (attack.camera_id,),
                        environment=context.environment, attack=attack,
                        artifacts={"texture": initial},
                    )
                    target = openpilot_plan_target(
                        decision.observation, decision.components, attack.camera_id,
                        gradient_frames=options.gradient_frames,
                    )
                    sites = _sites(
                        session, context, attack, segment, frames[index], target, initial,
                        site_rows,
                    )
                    if not sites:
                        sample_rows.append({
                            "scenario_id": segment.scenario_id, "decision_frame": index,
                            "status": "not_visible", "visible_sites": 0,
                        })
                        continue
                    if max(site.visible_pixels for site in sites) < options.min_visible_pixels:
                        sample_rows.append({
                            "scenario_id": segment.scenario_id, "decision_frame": index,
                            "status": "below_visible_threshold", "visible_sites": len(sites),
                        })
                        continue
                    gradient_indices = tuple(
                        site.image_index for site in sites[-options.gradient_frames:]
                    )
                    target = replace(target, gradient_image_indices=gradient_indices)
                    clean_lateral = _clean_lateral(session, target, sites, attack)
                    planned = _PlanTarget(target, sites, clean_lateral, segment.scenario_id, index)
                    sample = AdversarialSample(
                        torch.as_tensor(initial[..., :3].copy(), device=options.device)
                        .permute(2, 0, 1).float() / 255,
                        planned,
                    )
                    samples.append(sample)
                    sample_rows.append({
                        "scenario_id": segment.scenario_id, "decision_frame": index,
                        "status": "selected", "visible_sites": len(sites),
                        "gradient_frames": len(gradient_indices),
                        "clean_lateral_m": clean_lateral,
                    })
            if not samples:
                raise ValueError("No selected training decision has a visible lane patch")
            gradient_rows.extend(_gradients(samples, scorer, perturbation))

            def monitor(epoch: int, delta: torch.Tensor) -> None:
                if epoch not in (0, options.optimizer.epochs) and epoch % options.progress_interval:
                    return
                texture = perturbation.apply(samples[0], delta)
                values = _scores(samples, scorer, texture, options.optimizer.batch_size)
                progress_rows.append({"epoch": epoch, "mean_hinge_loss": float(values.mean())})

            result = options.optimizer.run(
                _Samples(samples), perturbation, scorer, _IdentityObjective(), monitor=monitor,
            )
            if result.export is None:
                raise RuntimeError("Lane patch optimization did not export a texture")
            final = result.export
            context.report.set_image(
                "lane_patch_texture", final, description="Deployed lane patch texture.",
            )
            return {"texture": final}
    finally:
        write_tables()


__all__ = ["LanePatchOptimization"]
