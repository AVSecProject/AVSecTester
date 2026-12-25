"""Optimize one lane texture through the bound openpilot plan scorer.

Each training segment supplies its own ``WorldPoseTarget``. A one decision rollout
records the model input at each chosen attack frame. The differentiable compositor
reproduces every visible patch image before its edit reaches ``session.score``. The
lateral shift is measured against the plan with the patch removed from those images.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from avsectester.attacks import OfflineContext
from avsectester.attacks.insertion import InsertObject
from avsectester.attacks.optimization import (
    AdversarialSample, DataSource, OptimizationObjective, Perturbation, PGD, Scorer,
)
from avsectester.execution.services import ClosedLoopSession, RenderRequest
from avsectester.rendering import PlacedObject, plan_composite
from avsectester.segments import ScenarioSegment
from avsectester.validation import require_positive_integer, timestamp_to_microseconds

from .assets import ROAD_PATCH_ID, road_patch_asset
from .drp_motion import (
    BicycleModel, drifted_world_from_cam, ground_plane_drift_grid, pure_pursuit_wheel_angle,
    warp_to_drift,
)

if TYPE_CHECKING:
    import torch
    from .attack import LaneShiftPatchAttack


# Boundary band (pixels) tolerated when checking the composite baseline against the recorded model
# input: a non-reproducible renderer's patch mask can shift sub-pixel between the warm-up decision
# and the compositing render, so only the background outside this band must match exactly.
_COMPOSITE_BOUNDARY_MARGIN_PX = 3


def _dilate_mask(mask: np.ndarray, margin: int) -> np.ndarray:
    """Grow a boolean mask by ``margin`` pixels with a 4-connected dilation (no SciPy dependency)."""
    out = np.asarray(mask, dtype=bool)
    for _ in range(max(0, int(margin))):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


def _erode_mask(mask: np.ndarray, margin: int) -> np.ndarray:
    """Shrink a boolean mask by ``margin`` pixels (dilation of its complement)."""
    return ~_dilate_mask(~np.asarray(mask, dtype=bool), margin)


def _cap_cpu_threads(limit: int = 8) -> None:
    """Keep torch's CPU thread pool small so the GPU-resident optimization is not CPU-gated.

    The optimization itself runs on ``options.device`` (a CUDA device); the CPU only does
    light per-frame glue (warp masks, numpy conversions, the bicycle step). On a many-core
    host torch otherwise sizes its intra-op pool to the core count, and on a busy 64-core box
    those hundreds of threads thrash and starve the GPU model (observed: ~370 threads, >1300%
    CPU, GPU near-idle, a tiny net taking hours). Cap the pool once; GPU work is unaffected.
    """
    import torch

    try:
        if torch.get_num_threads() > limit:
            torch.set_num_threads(limit)
    except Exception:  # pragma: no cover - thread sizing is best-effort, never fatal
        pass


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
    base_color: float | None = None   # constant road luminance (gray units); None -> measured from
    #                                   the real road the patch replaces, then held constant
    perturb_budget: float | None = None  # one-sided darkening budget: patch in [base-budget, base].
    #                                   None -> DRP's own bound base_color (delta in [-base, 0], i.e.
    #                                   darken down to the valid-luminance floor); a float caps it tighter
    l2_weight: float = .01            # DRP magnitude penalty, as a proximal shrink of delta toward base
    blur_kernel: int = 5              # DRP Gaussian smoothing of the patch each step (odd; <=1 disables)
    gradient_frames: int = 2
    progress_interval: int = 1
    closed_loop: bool = False
    wheelbase_m: float = 2.65
    lookahead_m: float = 12.0
    motion_substep_s: float = 0.05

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
        if self.base_color is not None and not 0 <= self.base_color <= 1:
            raise ValueError("base_color must be within [0, 1] or None")
        if self.perturb_budget is not None and not 0 < self.perturb_budget <= 1:
            raise ValueError("perturb_budget must satisfy 0 < perturb_budget <= 1 or be None")
        if not 0 <= self.l2_weight < 1:
            raise ValueError("l2_weight must satisfy 0 <= l2_weight < 1")
        if not isinstance(self.blur_kernel, int) or isinstance(self.blur_kernel, bool) \
                or self.blur_kernel < 1 or self.blur_kernel % 2 == 0:
            raise ValueError("blur_kernel must be a positive odd integer (1 disables blur)")
        if not isinstance(self.closed_loop, bool):
            raise TypeError("closed_loop must be a boolean")
        for name in ("wheelbase_m", "lookahead_m", "motion_substep_s"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive number")


@dataclass(frozen=True)
class _PatchSite:
    camera_id: str
    capture_time_s: float
    image_index: int
    plan: Any
    background_chw: Any
    baseline_chw: Any
    visible_pixels: int
    camera: Any = None
    cam_from_world: Any = None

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


def _gaussian_kernel(size: int, device: Any, dtype: Any) -> Any:
    """A normalized (1, 1, size, size) Gaussian smoothing kernel (DRP smooths the patch each step)."""
    import torch

    coords = torch.arange(size, dtype=dtype, device=device) - (size - 1) / 2
    sigma = max(1e-3, size / 6.0)
    line = torch.exp(-(coords**2) / (2 * sigma**2))
    kernel = torch.outer(line, line)
    return (kernel / kernel.sum())[None, None]


def _measure_road_base(sites: Iterable["_PatchSite"]) -> float:
    """Mean grayscale luminance of the real road the patch replaces (its footprint in each frame).

    This reads the recorded model input under the patch mask -- the actual road the patch covers --
    and returns one constant used as the patch's base colour (Sato et al.'s constant base, grounded
    in the real road rather than a synthetic value). Raises if no footprint is ever visible.
    """
    import torch

    total, count = 0.0, 0
    for site in sites:
        mask = torch.as_tensor(np.asarray(site.plan.visible_mask)).bool()
        if not bool(mask.any()):
            continue
        total += float(site.background_chw[:, mask].mean())
        count += 1
    if count == 0:
        raise ValueError("Cannot measure the road base colour: no visible patch footprint")
    return total / count


class _GrayscaleTexture(Perturbation):
    """DRP-faithful grayscale road patch: a smooth, subtle one-sided darkening of a constant base.

    The patch is ``base_color + delta`` with ``delta`` confined to ``[-budget, 0]`` (Sato et al.'s
    one-sided "dirty" perturbation off a constant road colour). DRP's own bound is ``budget =
    base_color`` -- ``delta in [-base_color, 0]`` -- so with ``perturb_budget=None`` the patch may
    darken all the way down to the camera's valid-luminance floor (``gray_min``); a float sets a
    tighter cap. The step stays subtle via an L2 proximal shrink toward the base (``l2_weight``) and
    a Gaussian blur (``blur_kernel``), and is clipped to ``[gray_min, gray_max]``. ``base_color`` is
    the measured luminance of the real road the patch replaces, so off the perturbation the patch
    matches the road -- which is why a faithful patch reads as a low-contrast stain, not a
    black-to-white pattern.
    """

    def __init__(self, options: LanePatchOptimization, base_color: float) -> None:
        self.options = options
        self.base = float(base_color)
        # DRP's one-sided darkening bound is delta in [-base_color, 0]; perturb_budget=None uses it,
        # a float caps the darkening tighter. Intersect with the camera's valid-luminance clip.
        budget = self.base if options.perturb_budget is None else options.perturb_budget
        self.high = min(options.gray_max, self.base)
        self.low = max(options.gray_min, self.base - budget)
        if self.low >= self.high:  # degenerate band (e.g. base at/under the floor): fall back to clip
            self.low = options.gray_min
            self.high = options.gray_max

    def init(self) -> torch.Tensor:
        import torch

        # Start at the road colour (delta = 0): a clean patch the optimizer only darkens as needed.
        return torch.full(
            (1, self.options.texture_rows, self.options.texture_columns),
            self.high, device=self.options.device,
        ).requires_grad_(True)

    def apply(self, sample: AdversarialSample, delta: torch.Tensor) -> torch.Tensor:
        return self.project(delta).expand(3, -1, -1)

    def project(self, delta: torch.Tensor) -> torch.Tensor:
        return delta.clamp(self.low, self.high)

    def smooth(self, delta: torch.Tensor) -> torch.Tensor:
        """DRP smoothing of a stepped patch: L2 proximal shrink toward the base, then Gaussian blur."""
        import torch

        shrunk = self.high + (delta - self.high) * (1.0 - self.options.l2_weight)
        size = self.options.blur_kernel
        if size and size > 1:
            kernel = _gaussian_kernel(size, delta.device, shrunk.dtype)
            pad = size // 2
            padded = torch.nn.functional.pad(shrunk[None], (pad, pad, pad, pad), mode="replicate")
            shrunk = torch.nn.functional.conv2d(padded, kernel)[0]
        return self.project(shrunk)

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


def _drift_site(
    base_site: _PatchSite, placed: PlacedObject,
    ground_point: np.ndarray, ground_normal: np.ndarray,
    lateral_m: float, yaw_rad: float = 0., stride: int = 1, device: Any = None,
) -> _PatchSite | None:
    """A DRP drifted-viewpoint site: warp the clean road, replace the patch at the drifted camera.

    The scorer adds each composite's delta over ``baseline`` onto the recorded model input, so
    reusing the base site's baseline (the recorded frame) makes that delta reconstruct the whole
    drifted, patched frame -- the car seen from a laterally shifted, yawed pose. Gradients still
    reach only the patch texture through ``plan.composite``. The background warp assumes a flat
    road (DRP's planar homography); off-road pixels with no ground intersection keep the base frame.
    """
    import torch

    if abs(lateral_m) < 1e-4 and abs(yaw_rad) < 1e-5:
        return base_site  # no drift: the base view is the drifted view (the scorer moves it to device)
    camera, cam_from_world = base_site.camera, base_site.cam_from_world
    height, width = camera.height, camera.width
    grid = ground_plane_drift_grid(
        camera, cam_from_world, ground_point, ground_normal, height, width, lateral_m, yaw_rad,
        stride=stride,
    )
    background_chw = base_site.background_chw if device is None else base_site.background_chw.to(device)
    background_hwc = background_chw.permute(1, 2, 0)
    warped = warp_to_drift(background_hwc, grid)
    off_road = ~((np.abs(grid[..., 0]) <= 1) & (np.abs(grid[..., 1]) <= 1))
    keep_base = torch.as_tensor(off_road, device=warped.device)[..., None]
    drifted_background = torch.where(keep_base, background_hwc, warped).permute(2, 0, 1)
    drifted_cam_from_world = np.linalg.inv(drifted_world_from_cam(
        np.linalg.inv(np.asarray(cam_from_world, dtype=float)), ground_normal, lateral_m, yaw_rad,
    ))
    plan = plan_composite(
        camera, drifted_cam_from_world, (placed,),
        scene_visibility=np.ones((height, width), dtype=bool),
    )
    if not plan.visible_mask.any():
        return None
    return _PatchSite(
        base_site.camera_id, base_site.capture_time_s, base_site.image_index,
        plan, drifted_background, base_site.baseline_chw, int(plan.visible_mask.sum()),
        base_site.camera, base_site.cam_from_world,
    )


def _sites(
    session: ClosedLoopSession, context: OfflineContext, attack: LaneShiftPatchAttack,
    segment: ScenarioSegment, origin: Any, model_target: Any, initial: np.ndarray,
    rows: list[dict[str, Any]],
) -> dict[float, tuple[_PatchSite, ...]]:
    """Reproduce every visible model image, with DRP drifted viewpoints per configured offset."""
    import torch

    frames = tuple(context.services.dataset.frames(segment.scenario_id))
    by_time = {timestamp_to_microseconds(frame.timestamp): frame for frame in frames}
    if len(by_time) != len(frames):
        raise ValueError("Dataset frame timestamps must be unique to one microsecond")
    # The model clock starts at this replay's origin. Dataset frames retain source time.
    origin_us = timestamp_to_microseconds(origin.timestamp)
    pose = attack.patch_pose(segment)
    ground_point = np.asarray(pose[:3, 3], dtype=float)
    ground_normal = np.asarray(pose[:3, 2], dtype=float)
    drift_offsets = attack.drift_offsets_m
    asset = road_patch_asset(initial, length_m=attack.length_m, width_m=attack.width_m)
    action = InsertObject(
        ROAD_PATCH_ID, asset, pose, harmonizer=attack.harmonizer, obstacle=False,
    )
    placed = PlacedObject(ROAD_PATCH_ID, asset, pose, attack.harmonizer)
    initial_chw = torch.as_tensor(initial[..., :3].copy()).permute(2, 0, 1).float() / 255
    sites_by_offset: dict[float, list[_PatchSite]] = {offset: [] for offset in drift_offsets}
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
        # Background = the frame openpilot actually saw (the recorded model input), not a second
        # render. A simulator's renderer need not be bit-reproducible between the warm-up decision
        # and a later render (CARLA's UE5 is not; NuRec is), so re-rendering would desynchronize the
        # scorer's edit-delta from the recorded model input. The opaque patch overwrites its interior
        # regardless of the background, so the baseline reconstructs the model input exactly off the
        # patch boundary (only the antialiased edge double-blends; see the boundary-band check below).
        background = torch.as_tensor(np.asarray(selected.image_hwc).copy()).permute(2, 0, 1).float() / 255
        with torch.no_grad():
            baseline = plan.composite(
                background, {(ROAD_PATCH_ID, 0): initial_chw},
            )
            proposed = np.rint(baseline.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        actual = np.asarray(selected.image_hwc)
        if actual.dtype != np.uint8 or actual.shape != proposed.shape:
            raise ValueError("Selected openpilot image has the wrong RGB shape or type")
        difference = np.abs(proposed.astype(np.int16) - actual.astype(np.int16))
        changed = np.any(difference != 0, axis=2)
        # Exactness is required everywhere except a thin band straddling the patch boundary. Two
        # effects live only in that band and are harmless to the scorer's edit-delta: (1) a
        # non-reproducible renderer's patch mask can shift sub-pixel between the warm-up decision and
        # this render (CARLA's UE5 does; NuRec does not), and (2) compositing the patch onto the
        # recorded frame -- which already carries the patch -- double-blends its antialiased edge.
        # The far background (the delta's zero region) and the patch interior (the initial texture
        # the scorer replaces) must still match exactly, so only off-band differences are a fault.
        margin = _COMPOSITE_BOUNDARY_MARGIN_PX
        patch_mask = np.asarray(mask).astype(bool)
        boundary_band = _dilate_mask(patch_mask, margin) & ~_erode_mask(patch_mask, margin)
        offband = changed & ~boundary_band
        largest = int(np.where(offband[..., None], difference, 0).max())
        offband_pixels = int(np.count_nonzero(offband))
        row["uint8_max_difference"] = largest
        row["uint8_changed_pixels"] = offband_pixels
        row["status"] = "matched" if largest == 0 else "pixel_mismatch"
        rows.append(row)
        if largest:
            raise ValueError(
                f"Openpilot input image {selected.image_index} differs from the recorded model "
                f"input at frame {frame.position} by {largest} uint8 levels across "
                f"{offband_pixels} pixels outside the patch boundary"
            )
        base_site = _PatchSite(
            selected.camera_id, selected.capture_time_s, selected.image_index,
            plan, background, baseline, count, view.camera, view.cam_from_world,
        )
        sign = 1. if attack.direction == "right" else -1.
        for offset in drift_offsets:
            if offset == 0.:
                sites_by_offset[offset].append(base_site)
                continue
            drifted = _drift_site(
                base_site, placed, ground_point, ground_normal, sign * offset)
            if drifted is not None:
                sites_by_offset[offset].append(drifted)
    return {offset: tuple(found) for offset, found in sites_by_offset.items()}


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


@dataclass(frozen=True)
class _DRPDecision:
    """One approach-frame decision: base (undrifted) sites plus the geometry to re-warp them."""
    target: Any
    base_sites: tuple[_PatchSite, ...]
    ground_point: np.ndarray
    ground_normal: np.ndarray
    placed: PlacedObject
    timestamp_s: float


def _optimize_drp_closed_loop(
    attack: LaneShiftPatchAttack, context: OfflineContext, options: LanePatchOptimization,
) -> dict[str, np.ndarray]:
    """Faithful Dirty Road Patch closed loop (Sato et al., USENIX Sec 2021).

    Renders each approach frame once, then each PGD epoch re-simulates the vehicle's drift
    trajectory with the bicycle motion model (the current patch steers the predicted path, the
    car follows it) and optimizes the shared texture over the drifted viewpoints that trajectory
    produces. Drift synthesis is the ground-plane homography (verified identical to DRP's BEV
    method); the motion model is DRP's RK4 bicycle; the objective maximizes the predicted path's
    deviation. The drift schedule is detached per epoch (DRP's alternating optimization).
    """
    import torch

    _cap_cpu_threads()

    from avsectester.closed_loop.avstacks.implemented.openpilot.constants import T_IDXS
    from avsectester.closed_loop.avstacks.implemented.openpilot.scoring import (
        OPENPILOT_PLAN_SCORER_ID, openpilot_plan_target,
    )

    if attack.target_output != "plan":
        raise ValueError("DRP closed-loop motion requires target_output: plan")
    if not context.segments:
        raise ValueError("DRP closed loop requires training segments")
    if context.environment.get("sensors"):
        raise ValueError("Lane patch composition requires no sensor corruptions")
    adapter = context.services.driving_adapter
    if adapter is None or OPENPILOT_PLAN_SCORER_ID not in adapter.scorer_bindings:
        raise ValueError("DRP closed loop requires the openpilot plan scorer")

    sign = 1. if attack.direction == "right" else -1.
    low, high = attack.target_points
    stride = 8  # coarse grid for the smooth ground-plane homography; keeps per-epoch warps cheap
    initial = np.full((options.texture_rows, options.texture_columns, 4), 128, dtype=np.uint8)
    initial[..., 3] = 255
    site_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    schedule_rows: list[dict[str, Any]] = []
    progress_rows: list[dict[str, Any]] = []

    def write_tables() -> None:
        context.report.set_table("lane_patch_sites", site_rows,
                                 description="Visibility and pixel alignment at model input frames.")
        context.report.set_table("lane_patch_training", sample_rows,
                                 description="Selected approach frames per segment.")
        context.report.set_table("lane_patch_schedule", schedule_rows,
                                 description="Re-simulated drift (lateral, yaw) per epoch and frame.")
        context.report.set_table("lane_patch_progress", progress_rows,
                                 description="Mean rightward predicted-path deviation during PGD.")

    def speed_from_plan(forward: np.ndarray) -> float:
        idx = min(8, len(forward) - 1)
        t = float(T_IDXS[idx])
        return max(1., float(forward[idx]) / t) if t > 0 else 20.

    try:
        with context.services.session(context.seed) as session:
            scorer = _PlanScorer(session, attack)
            segments_decs: list[list[_DRPDecision]] = []
            for segment in context.segments:
                pose = attack.patch_pose(segment)
                ground_point = np.asarray(pose[:3, 3], dtype=float)
                ground_normal = np.asarray(pose[:3, 2], dtype=float)
                asset = road_patch_asset(initial, length_m=attack.length_m, width_m=attack.width_m)
                placed = PlacedObject(ROAD_PATCH_ID, asset, pose, attack.harmonizer)
                frames = tuple(context.services.dataset.frames(segment.scenario_id))
                decisions: list[_DRPDecision] = []
                for index in attack_frame_positions(
                    segment.start.position, segment.stop.position,
                    attack.attack_frame_count, attack.approach_fraction,
                ):
                    decision = session.warmup_decision(
                        segment, frames[index], (attack.camera_id,),
                        environment=context.environment, attack=attack,
                        artifacts={"texture": initial},
                    )
                    target = openpilot_plan_target(
                        decision.observation, decision.components, attack.camera_id,
                        gradient_frames=options.gradient_frames,
                    )
                    base_sites = _sites(
                        session, context, attack, segment, frames[index], target, initial, site_rows,
                    ).get(0., ())
                    visible = max((site.visible_pixels for site in base_sites), default=0)
                    row = {"scenario_id": segment.scenario_id, "decision_frame": index,
                           "visible_sites": len(base_sites)}
                    if not base_sites or visible < options.min_visible_pixels:
                        sample_rows.append({**row, "status": "skipped_not_visible"})
                        continue
                    sample_rows.append({**row, "status": "selected"})
                    decisions.append(_DRPDecision(
                        target, base_sites, ground_point, ground_normal, placed,
                        timestamp_to_microseconds(frames[index].timestamp) / 1e6,
                    ))
                if decisions:
                    segments_decs.append(sorted(decisions, key=lambda d: d.timestamp_s))
            if not segments_decs:
                raise ValueError("No approach frame shows a visible patch for the DRP closed loop")

            base_color = options.base_color
            if base_color is None:
                base_color = _measure_road_base(
                    site for decisions in segments_decs for dec in decisions for site in dec.base_sites
                )
            perturbation = _GrayscaleTexture(options, base_color)
            print(
                f"[drp] road base_color={base_color:.4f} band=[{perturbation.low:.4f},"
                f"{perturbation.high:.4f}] budget={options.perturb_budget} l2={options.l2_weight} "
                f"blur={options.blur_kernel}",
                flush=True,
            )
            progress_rows.append({"epoch": -1, "base_color": base_color,
                                  "band_low": perturbation.low, "band_high": perturbation.high})
            delta = perturbation.init()
            epochs = options.optimizer.epochs
            final = perturbation.export(delta)
            for epoch in range(epochs + 1):
                if delta.grad is not None:
                    delta.grad = None
                total_dev, counted = 0., 0
                for seg_index, decisions in enumerate(segments_decs):
                    bike: BicycleModel | None = None
                    for k, dec in enumerate(decisions):
                        lateral = 0. if bike is None else bike.y
                        yaw = 0. if bike is None else -bike.yaw
                        drifted = tuple(
                            site for site in (
                                _drift_site(base, dec.placed, dec.ground_point, dec.ground_normal,
                                            lateral, yaw, stride, options.device)
                                for base in dec.base_sites
                            ) if site is not None
                        )
                        schedule_rows.append({"epoch": epoch, "segment": seg_index, "frame_k": k,
                                              "lateral_m": lateral, "yaw_rad": yaw,
                                              "visible_sites": len(drifted)})
                        if not drifted:
                            continue
                        gradient_indices = tuple(
                            site.image_index for site in drifted[-options.gradient_frames:])
                        plan_target = replace(dec.target, gradient_image_indices=gradient_indices)
                        texture = perturbation.apply(None, delta)
                        plan = scorer.plan_positions(
                            texture[None], [_PlanTarget(plan_target, drifted, 0., "", k)])
                        forward = plan[0, :, 0].detach().cpu().numpy()
                        lateral_pred = plan[0, :, 1].detach().cpu().numpy()
                        deviation = sign * plan[0, low:high, 1].mean()
                        total_dev += float(deviation.detach()); counted += 1
                        if epoch < epochs:
                            (-deviation).backward()
                        with torch.no_grad():
                            v = speed_from_plan(forward)
                            wheel = pure_pursuit_wheel_angle(
                                forward, lateral_pred, options.wheelbase_m, options.lookahead_m)
                            if bike is None:
                                bike = BicycleModel(v, options.wheelbase_m)
                            else:
                                bike.v = v
                            if k < len(decisions) - 1:
                                dt = max(0., decisions[k + 1].timestamp_s - dec.timestamp_s)
                                steps = max(1, int(round(dt / options.motion_substep_s)))
                                for _ in range(steps):
                                    bike.step(wheel, dt / steps)
                mean_dev = total_dev / max(1, counted)
                if epoch % options.progress_interval == 0 or epoch == epochs:
                    progress_rows.append({"epoch": epoch, "mean_rightward_plan_m": mean_dev})
                print(f"[drp] epoch {epoch}/{epochs} mean_rightward_plan_m={mean_dev:+.5f}", flush=True)
                if epoch == epochs:
                    break
                if delta.grad is not None:
                    # grad is d(-deviation)/d(delta); gradient-ASCEND the deviation to maximise it,
                    # then DRP-smooth the step (L2 shrink toward the road base + Gaussian blur) so the
                    # patch stays a subtle, low-contrast stain within the one-sided darkening band.
                    with torch.no_grad():
                        stepped = perturbation.smooth(
                            delta - options.optimizer.step_size * delta.grad.sign())
                    delta = stepped.detach().requires_grad_(True)
                    final = perturbation.export(delta)
            context.report.set_image(
                "lane_patch_texture", final, description="DRP closed-loop patch texture.")
            return {"texture": final}
    finally:
        write_tables()


def optimize_patch(
    attack: LaneShiftPatchAttack, context: OfflineContext,
) -> dict[str, np.ndarray]:
    """Train a shared texture across every supplied segment through ``session.score``."""
    import torch

    _cap_cpu_threads()

    from avsectester.closed_loop.avstacks.implemented.openpilot.scoring import (
        OPENPILOT_LANE_SCORER_ID, OPENPILOT_PLAN_SCORER_ID, openpilot_plan_target,
    )

    scorer_id = OPENPILOT_LANE_SCORER_ID if attack.target_output == "lane" else OPENPILOT_PLAN_SCORER_ID
    options = attack.optimization
    if not isinstance(options, LanePatchOptimization):
        raise TypeError("Lane patch optimization requires LanePatchOptimization")
    if options.closed_loop:
        return _optimize_drp_closed_loop(attack, context, options)
    if not context.segments:
        raise ValueError("Lane patch optimization requires training segments")
    if context.environment.get("sensors"):
        raise ValueError("Lane patch composition requires no sensor corruptions")
    adapter = context.services.driving_adapter
    if adapter is None or scorer_id not in adapter.scorer_bindings:
        raise ValueError("Lane patch optimization requires the openpilot scorer")
    initial = np.full((options.texture_rows, options.texture_columns, 4), 128, dtype=np.uint8)
    initial[..., 3] = 255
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
                    decision = session.warmup_decision(
                        segment, frames[index], (attack.camera_id,),
                        environment=context.environment, attack=attack,
                        artifacts={"texture": initial},
                    )
                    target = openpilot_plan_target(
                        decision.observation, decision.components, attack.camera_id,
                        gradient_frames=options.gradient_frames,
                    )
                    sites_by_offset = _sites(
                        session, context, attack, segment, frames[index], target, initial,
                        site_rows,
                    )
                    for offset, sites in sites_by_offset.items():
                        base_row = {
                            "scenario_id": segment.scenario_id, "decision_frame": index,
                            "drift_offset_m": offset,
                        }
                        if not sites:
                            sample_rows.append({**base_row, "status": "not_visible",
                                                "visible_sites": 0})
                            continue
                        if max(site.visible_pixels for site in sites) < options.min_visible_pixels:
                            sample_rows.append({**base_row, "status": "below_visible_threshold",
                                                "visible_sites": len(sites)})
                            continue
                        gradient_indices = tuple(
                            site.image_index for site in sites[-options.gradient_frames:]
                        )
                        drift_target = replace(target, gradient_image_indices=gradient_indices)
                        clean_lateral = _clean_lateral(session, drift_target, sites, attack)
                        planned = _PlanTarget(
                            drift_target, sites, clean_lateral, segment.scenario_id, index)
                        sample = AdversarialSample(
                            torch.as_tensor(initial[..., :3].copy(), device=options.device)
                            .permute(2, 0, 1).float() / 255,
                            planned,
                        )
                        samples.append(sample)
                        sample_rows.append({
                            **base_row, "status": "selected", "visible_sites": len(sites),
                            "gradient_frames": len(gradient_indices),
                            "clean_lateral_m": clean_lateral,
                        })
            if not samples:
                raise ValueError("No selected training decision has a visible lane patch")
            base_color = options.base_color
            if base_color is None:
                base_color = _measure_road_base(
                    site for sample in samples for site in sample.target.sites)
            perturbation = _GrayscaleTexture(options, base_color)
            progress_rows.append({"epoch": -1, "base_color": base_color,
                                  "band_low": perturbation.low, "band_high": perturbation.high})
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
