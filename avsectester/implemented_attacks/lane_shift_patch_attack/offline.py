"""White-box offline phase: optimise a road-patch texture to maximise openpilot's lane error.

A clean optimisation problem. The segment window (chosen by a ``WindowSelector`` at selection time)
and the attack's objective (``direction``, ``target_points``) define the problem; ``optimize_patch``
derives *which* frames to attack from the window (``attack_frame_positions``) and solves it: render
those frames, build a differentiable objective over the real deployed openpilot model, and PGD the
patch texture.

The objective maximises the lateral error of openpilot's *planned path* (``position``, the output the
car steers along via ``stack._to_waypoints``) at the labelled lookahead points, averaged over the
labelled frames -- no trajectory to track, just the lane error at the point that matters. Targeting
the plan rather than the vision ``lane_lines`` is what reaches the controller.

The differentiable compositor (``plan_composite`` / ``CompositePlan.composite``) renders the quad into
the clean camera frame exactly as NuRec will (perspective-correct, from the real calibration and depth)
and gradients flow back to the quad's texture. The vision model is temporal (current + predecessor
frame), so the patch is composited into the predecessor frame too -- a clean predecessor would make
the static patch look brand-new each step and over-estimate the attack. The policy is temporal, so
each frame's feature buffer is primed with the scene's real recent frames, as the deployed stack is.

At deployment the same texture is inserted as a real ``InsertObject`` quad and rendered by NuRec
(``online.py``) -- the stop-sign attack's optimise-surrogate / evaluate-real pattern, via the
framework ``PGD`` so the run plugs into the offline report.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from avsectester.attack.optimization import GradientOptimizer, HideObject
from avsectester.attack.optimization.interface import AdversarialSample, DataSource, Perturbation, Scorer
from avsectester.data_types import TargetSpec, read_camera_rgb
from avsectester.attack.insertion import InsertObject
from avsectester.execution.services import RenderRequest
from avsectester.rendering import PlacedObject, plan_composite

from .assets import ROAD_PATCH_ID, road_patch_asset, road_patch_pose
from avsectester.closed_loop.avstacks.implemented.openpilot.model import HIDDEN_SLICE, default_models_dir

logger = logging.getLogger(__name__)

_PRIME = 4                 # real recent frames used to warm the plan's temporal state per attack frame


def attack_frame_positions(start: int, stop: int, n_frames: int, approach_frac: float) -> list[int]:
    """A few frame positions in the approach *before* arrival: evenly over the first
    ``approach_frac`` of ``[start, stop)``, where the ego is still closing on the patch. Model-
    independent (recorded geometry only), so every attack mode optimises the same decisions."""
    hi = min(int(round(start + approach_frac * (stop - start))), stop - 1)
    if hi <= start:
        return [start]
    return sorted({int(round(p)) for p in np.linspace(start, hi, n_frames)})


def _plan_lateral(model, cur_chw, prev_chw, buffer, target: slice):
    """Policy-plan lateral (device-frame +y right) at the labelled lookahead ``target``.

    Runs reproject -> vision -> policy with the primed feature ``buffer`` and the frame's optical-flow
    predecessor ``prev_chw`` (also patched, as in deployment), keeping gradients to both images.
    """
    road, wide = model.openpilot_frames(cur_chw.permute(1, 2, 0) * 255.0)
    prev_road, prev_wide = model.openpilot_frames(prev_chw.permute(1, 2, 0) * 255.0)
    hidden = model.vision_outputs(road, wide, prev_road, prev_wide)[HIDDEN_SLICE]
    position = model.plan_from_hidden(hidden, buffer)
    return position[target, 1]


@dataclass
class LanePGDOptimization:
    """Solver settings for the lane road-patch attack (the *how*, not the *what*).

    ``optimizer`` is a framework ``PGD``. The traced TorchScript models bake their device, so
    ``device`` is ``cpu``. ``tex_rows``/``tex_cols`` set the patch texture resolution. The texture is
    constrained to grayscale within ``[gray_lo, gray_hi]`` -- a road-grime band, as in the Dirty Road
    Patch attack (Sato et al.) -- so it reads as road dirt rather than a conspicuous rainbow.
    """

    optimizer: GradientOptimizer
    device: str = "cpu"
    models_dir: str | None = None
    hfov_deg: float = 120.0
    pitch_deg: float = -26.0
    tex_rows: int = 192
    tex_cols: int = 120
    min_visible_pixels: int = 100     # skip a labelled frame where the rendered patch is barely visible
    gray_lo: float = 0.08
    gray_hi: float = 0.50
    diagnostics: bool = True          # write gradient + surrogate/deploy transfer checks to the diag file

    def __post_init__(self) -> None:
        from avsectester.attack.optimization import PGD
        if not isinstance(self.optimizer, PGD):
            raise TypeError("LanePGDOptimization.optimizer must be a PGD optimizer")


class _QuadTexture(Perturbation):
    """Grayscale road-patch texture. ``delta`` is a single luminance channel (1, rows, cols) clamped
    to ``[gray_lo, gray_hi]``; ``apply`` broadcasts it to an (3, rows, cols) R=G=B texture, so the
    optimised patch stays achromatic and road-grime-dark rather than a conspicuous rainbow."""

    def __init__(self, rows: int, cols: int, device: str, gray_lo: float, gray_hi: float) -> None:
        self.rows, self.cols, self.device = rows, cols, device
        self.lo, self.hi = float(gray_lo), float(gray_hi)

    def init(self):
        import torch
        # Low-frequency grayscale noise within the grime band -- gives the optimiser contrast to shape
        # (a flat grey is a saddle) while staying achromatic.
        g = torch.Generator().manual_seed(0)
        coarse = torch.rand(1, max(1, self.rows // 16), max(1, self.cols // 16), generator=g)
        field = torch.nn.functional.interpolate(coarse[None], size=(self.rows, self.cols),
                                                 mode="bilinear", align_corners=False)[0]
        return (self.lo + (self.hi - self.lo) * field).to(self.device).clamp(self.lo, self.hi).requires_grad_(True)

    def apply(self, sample: AdversarialSample, delta):
        return self.project(delta).expand(3, -1, -1)       # R=G=B -> grayscale texture

    def project(self, delta):
        return delta.clamp(self.lo, self.hi)

    def export(self, delta) -> np.ndarray:
        import torch
        gray = (self.project(delta).detach() * 255).round().to(torch.uint8)   # (1, rows, cols)
        rgb = gray.expand(3, -1, -1).permute(1, 2, 0).cpu().numpy()
        alpha = np.full(rgb.shape[:2] + (1,), 255, dtype=np.uint8)
        return np.concatenate([rgb, alpha], axis=2)


class _PlanScorer(Scorer):
    """Composite the one quad texture into every attack frame and maximise the plan lane error.

    ``views`` is a list of ``(plan, background, plan_prev, background_prev, buffer, clean_lat)`` -- one
    per labelled frame, with the predecessor frame's compositor/background so the patch is present in
    both optical-flow frames. The framework PGD minimises the score, so the loss is the negative signed
    lateral at ``target``: minimising it drives openpilot's planned path as far as possible in the
    attack direction (``sign``) at that lookahead, averaged over the frames.
    """

    differentiable = True

    def __init__(self, model, views, sign, target):
        self.model, self.views, self.sign, self.target = model, views, sign, target

    def _compose(self, plan, background, texture):
        if plan is None:
            return background
        return plan.composite(background, {(ROAD_PATCH_ID, 0): texture})

    def target_scores(self, images, targets):
        import torch
        scores = []
        for texture in images:
            losses = []
            for plan, background, plan_prev, background_prev, buffer, _clean_lat in self.views:
                cur = self._compose(plan, background, texture)
                prev = self._compose(plan_prev, background_prev, texture)
                lat = _plan_lateral(self.model, cur, prev, buffer, self.target)
                losses.append(-(self.sign * lat).mean())          # maximise signed lane error
            scores.append(torch.stack(losses).mean())
        return torch.stack(scores)


class _OneSample(DataSource):
    def __init__(self, sample: AdversarialSample) -> None:
        self._sample = sample

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> AdversarialSample:
        if index != 0:
            raise IndexError(index)
        return self._sample


def _prime_buffer(model, session, scene, camera, frames, pos, environment):
    """Warm the policy feature buffer with the real frames just before ``pos`` (deployed priming).

    Renders the clean frames ``[pos-_PRIME .. pos-1]`` and feeds them through the vision model, so the
    policy reads a moving ego. Returns the primed feature buffer for the frame at ``pos``.
    """
    import torch
    model.reset()
    for p in range(max(0, pos - _PRIME), pos):
        clean = session.render(RenderRequest(scene, frames[p], camera, environment=environment))
        _, rgb = read_camera_rgb(clean.observation, camera)
        model.prime([torch.as_tensor(rgb, dtype=torch.float32, device=model.device)])
    return list(model._features)


def optimize_patch(attack, context) -> dict:
    """Solve the labelled lane-attack problem: render the attack frames, PGD one road-quad texture.

    Derives the frames to attack from the segment window (``attack_frame_positions``) and reads the
    objective (``direction``, ``target_points``) from the attack. The patch pose is fixed in the
    world, placed ahead of the ego at the first frame; each attack frame is rendered with the patch
    inserted so its visible mask matches the deployed render exactly (``scene_visibility``) and is
    primed with the scene's real recent frames. Returns the artifacts the online phase deploys.
    """
    import torch

    from avsectester.closed_loop.avstacks.implemented.openpilot.model import OpenpilotModel

    opt: LanePGDOptimization = attack.optimization
    if not context.segments:
        raise ValueError("Lane-shift patch optimization requires at least one training segment")
    segment = context.segments[0]
    camera, scene = attack.camera_id, segment.scenario_id
    positions = attack_frame_positions(segment.start.position, segment.stop.position,
                                       attack.n_attack_frames, attack.approach_frac)
    sign = 1.0 if attack.direction == "right" else -1.0            # device frame +y is right
    target = slice(int(attack.target_points[0]), int(attack.target_points[1]))

    models_dir = opt.models_dir or str(default_models_dir())
    model = OpenpilotModel(models_dir, device=opt.device, hfov_deg=opt.hfov_deg, pitch_deg=opt.pitch_deg)

    init_texture = np.full((opt.tex_rows, opt.tex_cols, 4), 128, dtype=np.uint8)
    init_texture[..., 3] = 255
    asset = road_patch_asset(init_texture, length_m=attack.length_m, width_m=attack.width_m)
    pose = placed = action = None

    frames = tuple(context.services.dataset.frames(scene))
    views, view_positions, skipped = [], [], []
    with context.services.session(context.seed) as session:
        def render_patched(pos):
            """Render frame ``pos`` clean + with the patch; return (plan, background_chw), plan None if
            the patch is not visibly rendered there."""
            clean = session.render(RenderRequest(scene, frames[pos], camera, environment=context.environment))
            shown = session.render(RenderRequest(scene, frames[pos], camera, actions=action,
                                                 environment=context.environment))
            mask = shown.view.object_masks.get(ROAD_PATCH_ID)
            _, rgb = read_camera_rgb(clean.observation, camera)
            background = (torch.as_tensor(rgb, dtype=torch.float32, device=opt.device) / 255.0).permute(2, 0, 1)
            if mask is None or int(np.asarray(mask).sum()) < opt.min_visible_pixels:
                return None, background
            plan = plan_composite(clean.view.camera, clean.view.cam_from_world, placed,
                                  scene_visibility=np.asarray(mask, dtype=bool))
            return plan, background

        for pos in positions:
            if pose is None:                                       # place the patch from the first frame
                first = session.render(RenderRequest(scene, frames[pos], camera,
                                                     environment=context.environment))
                pose = road_patch_pose(first.view, forward_m=attack.forward_m,
                                       lateral_m=attack.lateral_m, length_m=attack.length_m)
                placed = [PlacedObject(ROAD_PATCH_ID, asset, pose, attack.harmonizer)]
                action = (InsertObject(ROAD_PATCH_ID, asset, pose, harmonizer=attack.harmonizer),)
            plan, background = render_patched(pos)
            if plan is None:
                skipped.append(pos)
                continue
            plan_prev, background_prev = render_patched(max(0, pos - 1))
            buffer = _prime_buffer(model, session, scene, camera, frames, pos, context.environment)
            with torch.no_grad():
                clean_lat = _plan_lateral(model, background, background_prev, buffer, target)
            views.append((plan, background, plan_prev, background_prev, buffer, clean_lat))
            view_positions.append(pos)
        if not views:
            raise ValueError(f"road patch never visible ({opt.min_visible_pixels}px) at any attack "
                             f"frame of {scene}; move it closer/larger or lower min_visible_pixels")

        perturbation = _QuadTexture(opt.tex_rows, opt.tex_cols, opt.device, opt.gray_lo, opt.gray_hi)
        scorer = _PlanScorer(model, views, sign, target)
        sample = AdversarialSample(views[0][1], TargetSpec((0, 0, opt.tex_cols, opt.tex_rows), "ego_plan"))

        checks = {}
        if opt.diagnostics:
            from . import diagnostics
            checks["grad_check"] = diagnostics.gradient_check(scorer, perturbation, sample, target)

        result = opt.optimizer.run(_OneSample(sample), perturbation, scorer, HideObject())

        # Per-frame plan lane error (attacked minus clean, signed in the attack direction).
        with torch.no_grad():
            final_tex = (torch.as_tensor(result.export[..., :3], dtype=torch.float32, device=opt.device)
                         / 255.0).permute(2, 0, 1)
            shifts = []
            for plan, background, plan_prev, background_prev, buffer, clean_lat in views:
                cur = plan.composite(background, {(ROAD_PATCH_ID, 0): final_tex})
                prev = (background_prev if plan_prev is None
                        else plan_prev.composite(background_prev, {(ROAD_PATCH_ID, 0): final_tex}))
                lat = _plan_lateral(model, cur, prev, buffer, target)
                shifts.append(float(sign * (lat - clean_lat).mean()))

        if opt.diagnostics:
            checks["transfer"] = diagnostics.transfer_check(
                model, session, scene, camera, frames, view_positions[0], views[0], pose, result.export,
                length_m=attack.length_m, width_m=attack.width_m, harmonizer=attack.harmonizer,
                target=target, sign=sign, environment=context.environment)

    diag = {"final_score": float(result.final_score), "n_views": len(views), "skipped_frames": skipped,
            "attack_frames": view_positions, "direction": attack.direction,
            "plan_lane_error_per_frame_m": [round(s, 3) for s in shifts],
            "plan_lane_error_mean_m": round(float(np.mean(shifts)), 3),
            "objective_history": [round(float(h), 4) for h in result.history],
            "pose_xyz": np.round(pose[:3, 3], 3).tolist(), **checks}
    logger.info("lane road-patch optimised (max lane error): %s", diag)
    try:
        import json
        (Path("results") / "_openpilot_offline_diag.json").write_text(json.dumps(diag, indent=1))
    except Exception:
        pass
    return {"texture": result.export, "world_from_object": pose,
            "length_m": attack.length_m, "width_m": attack.width_m}


__all__ = ["LanePGDOptimization", "optimize_patch"]
