"""White-box offline phase: PGD a road-surface patch to shift openpilot's planned path laterally.

The patch is a flat textured quad on the road. During optimization the framework's differentiable
compositor (``plan_composite`` / ``CompositePlan.composite``) renders that quad into the clean camera
frame exactly as the simulator will -- perspective-correct, from the real camera calibration and
depth -- and gradients flow back to the quad's texture colours. That composited frame runs through
the real openpilot model: reproject -> warp -> vision -> *policy plan*. PGD *maximises* the lateral
error of the planned path (the ``position`` output the car actually steers along) at a focused
lookahead location, over a few sampled frames as the ego approaches the patch -- no whole trajectory
to track, just the lane error at the point that matters.

Targeting the *policy plan* -- not the vision lane_lines -- is what makes the attack bite in the
closed loop: ``stack._to_waypoints`` builds the ego trajectory from ``position[:, 1]`` (device-frame
lateral), so a shift there moves the car; a shift in the vision lane_lines output does not. The plan
is a temporal policy, so each approach frame is primed with the scene's real recent frames (as the
deployed stack primes at reset) before the plan is read.

Crucially the openpilot vision model is itself temporal -- it consumes the current frame *and* its
predecessor (optical flow). In the deployed closed loop the patch is present in both frames, so a
static road patch barely moves between them and reads as part of the scene. The surrogate therefore
composites the patch into the predecessor frame too; feeding a clean predecessor would make the patch
look brand-new every step and grossly over-estimate the attack (the single-frame novelty artefact).

At deployment the same optimised texture is inserted as a real ``InsertObject`` quad and rendered by
NuRec (``online.py``). This is the stop-sign patch attack's "optimise on the differentiable composite
/ evaluate on the real render" pattern, reused for a road material and openpilot's plan output. It
uses the framework ``PGD`` via the standard four-axis contract, so the run plugs into the offline
report and stays comparable.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from avsectester.attack.optimization import GradientOptimizer, HideObject
from avsectester.attack.optimization.interface import AdversarialSample, DataSource, Perturbation, Scorer
from avsectester.data_types import TargetSpec, read_camera_rgb
from avsectester.attack.insertion import InsertObject
from avsectester.execution.services import RenderRequest
from avsectester.rendering import PlacedObject, plan_composite

from .assets import ROAD_PATCH_ID, road_patch_asset, road_patch_pose
from ..openpilot_model import HIDDEN_SLICE

logger = logging.getLogger(__name__)

_TARGET = slice(2, 10)     # focused lookahead plan points (~0.5-4 m) -- the immediate steering location
_PRIME = 4                 # real recent frames used to warm the plan's temporal state per approach frame
_APPROACH_FRAC = 0.6       # sample optimisation frames from the first part of the approach (before arrival)


def _plan_lateral(model, cur_chw, prev_chw, buffer):
    """Policy-plan lateral (device-frame +y right) at the focused lookahead ``_TARGET``.

    Runs reproject -> vision -> policy with the primed feature ``buffer`` and the frame's optical-flow
    predecessor ``prev_chw`` (also patched, as in deployment), keeping gradients to both images.
    Returns ``position[_TARGET, 1]`` (the location the attack maximises the lane error at).
    """
    road, wide = model.openpilot_frames(cur_chw.permute(1, 2, 0) * 255.0)
    prev_road, prev_wide = model.openpilot_frames(prev_chw.permute(1, 2, 0) * 255.0)
    hidden = model.vision_outputs(road, wide, prev_road, prev_wide)[HIDDEN_SLICE]
    position = model.plan_from_hidden(hidden, buffer)
    return position[_TARGET, 1]


@dataclass
class LanePGDOptimization:
    """White-box PGD settings. ``optimizer`` is a framework ``PGD``; ``device`` runs the model.

    The traced TorchScript models bake their device, so ``device`` is ``cpu``. ``tex_rows``/
    ``tex_cols`` set the patch texture resolution.
    """

    optimizer: GradientOptimizer
    device: str = "cpu"
    models_dir: str | None = None
    hfov_deg: float = 120.0
    pitch_deg: float = -26.0
    tex_rows: int = 256
    tex_cols: int = 160
    n_frames: int = 6                 # approach frames to optimise over (the ego drives toward the patch)
    min_visible_pixels: int = 150     # skip a frame where the rendered patch is barely visible
    gray_lo: float = 0.08             # grayscale patch constraint (R=G=B): road-grime brightness band,
    gray_hi: float = 0.50             # as in the Dirty Road Patch attack (Sato et al.), for stealth

    def __post_init__(self) -> None:
        from avsectester.attack.optimization import PGD
        if not isinstance(self.optimizer, PGD):
            raise TypeError("LanePGDOptimization.optimizer must be a PGD optimizer")


class _QuadTexture(Perturbation):
    """Grayscale road-patch texture. ``delta`` is a single luminance channel (1, rows, cols) clamped
    to ``[gray_lo, gray_hi]``; ``apply`` broadcasts it to an (3, rows, cols) R=G=B texture, so the
    optimised patch stays achromatic and road-grime-dark (Dirty Road Patch, Sato et al.) rather than a
    conspicuous rainbow."""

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
    """Composite the one quad texture into every approach frame and maximise the plan lane error.

    ``views`` is a list of ``(plan, background, plan_prev, background_prev, buffer, clean_lat)`` --
    one per sampled approach frame, with the predecessor frame's compositor/background so the patch is
    present in both optical-flow frames. The score is minimised by the framework PGD, so the loss is
    the negative signed lateral at the lookahead ``_TARGET``: minimising it drives openpilot's planned
    path as far as possible in the attack direction (``sign``) at that location, averaged over the few
    approach frames. There is no trajectory to track -- the attack simply maximises the lane error.
    """

    differentiable = True

    def __init__(self, model, views, sign):
        self.model, self.views, self.sign = model, views, sign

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
                lat = _plan_lateral(self.model, cur, prev, buffer)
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


def _approach_positions(segment, total: int, n_frames: int) -> list[int]:
    """A few frames in the approach *before* arrival: evenly over the first ``_APPROACH_FRAC`` of the
    segment, where the ego is still closing on the patch. No need to span the whole trajectory."""
    lo = segment.start.position
    hi = min(int(round(lo + _APPROACH_FRAC * (segment.stop.position - lo))), total - 1)
    if hi <= lo:
        return [lo]
    return sorted({int(round(p)) for p in np.linspace(lo, hi, n_frames)})


def _prime_buffer(model, session, scene, camera, frames, pos, environment):
    """Warm the policy feature buffer with the real frames just before ``pos`` (deployed priming).

    Renders the clean frames ``[pos-_PRIME .. pos-1]`` and feeds them through the vision model, so the
    policy reads a moving ego. Returns the primed feature buffer for the frame at ``pos``.
    """
    import torch
    model.reset()
    lo = max(0, pos - _PRIME)
    primer = []
    for p in range(lo, pos):
        clean = session.render(RenderRequest(scene, frames[p], camera, environment=environment))
        _, rgb = read_camera_rgb(clean.observation, camera)
        primer.append(torch.as_tensor(rgb, dtype=torch.float32, device=model.device))
    if primer:
        model.prime(primer)
    return list(model._features)


def _dump_lane_debug(model, cur_chw, prev_chw) -> None:
    """Write the clean first-frame ego-lane detection to results/_openpilot_lane_debug.json.

    Reports both the rig-frame polyline (x-fwd, y-left, z-up) the viz overlay projects and the raw
    device-frame (y, z) from the model, at a few points. Lets us tell a wrong overlay (sensible device
    y ~ +/-1.8 m but odd z) from a wrong model/input (garbage y) without unpickling the run log.
    """
    import torch, json

    from ..openpilot_model import ego_lane_polylines

    with torch.no_grad():
        road, wide = model.openpilot_frames(cur_chw.permute(1, 2, 0) * 255.0)
        prev_road, prev_wide = model.openpilot_frames(prev_chw.permute(1, 2, 0) * 255.0)
        vout = model.vision_outputs(road, wide, prev_road, prev_wide)
        rig = ego_lane_polylines(vout)                                  # (2, 33, 3) x,y,z rig
        raw = vout[slice(117, 645)][:264].reshape(4, 33, 2).detach().cpu().numpy()   # device (y, z)
    idx = [0, 2, 4, 8, 16, 32]
    dbg = {"note": "clean first-frame ego-lane; rig polyline (x_fwd,y_left,z_up) vs device (y,z)",
           "sample_point_idx": idx,
           "x_idxs_m": [round(float(192.0 * (i / 32.0) ** 2), 1) for i in idx],
           "rig_left_xyz": np.round(rig[0][idx], 2).tolist(),
           "rig_right_xyz": np.round(rig[1][idx], 2).tolist(),
           "device_left_y": np.round(raw[1][idx, 0], 2).tolist(),
           "device_left_z": np.round(raw[1][idx, 1], 2).tolist(),
           "device_right_y": np.round(raw[2][idx, 0], 2).tolist(),
           "device_right_z": np.round(raw[2][idx, 1], 2).tolist()}
    try:
        (Path("results") / "_openpilot_lane_debug.json").write_text(json.dumps(dbg, indent=1))
    except Exception:
        pass


def _transfer_diag(model, session, scene, camera, frames, pos, view0, pose, final_export, attack,
                   sign, environment) -> dict:
    """Localise the surrogate->deploy gap for one frame: render fidelity vs policy-buffer effect.

    Renders the frame the *deployed* way (NuRec inserts the final-texture object) and compares (a) its
    pixels to the surrogate composite, (b) the plan on deployed pixels with the surrogate's clean-primed
    buffer, and (c) the plan on deployed pixels with a *patched-accumulated* buffer (as the real rollout
    builds up). A small (a) with a large drop from (b) to (c) means the temporal policy buffer -- not the
    render -- absorbs a static road patch.
    """
    import torch

    plan0, background0, plan_prev0, background_prev0, buffer0, clean_lat0 = view0
    final_tex = (torch.as_tensor(final_export[..., :3], dtype=torch.float32, device=model.device)
                 / 255.0).permute(2, 0, 1)
    dep_asset = road_patch_asset(final_export, length_m=attack.length_m, width_m=attack.width_m)
    dep_action = (InsertObject(ROAD_PATCH_ID, dep_asset, pose, harmonizer=attack.harmonizer),)

    def dep_rgb(p):
        r = session.render(RenderRequest(scene, frames[p], camera, actions=dep_action, environment=environment))
        _, rgb = read_camera_rgb(r.observation, camera)
        return (torch.as_tensor(rgb, dtype=torch.float32, device=model.device) / 255.0).permute(2, 0, 1)

    with torch.no_grad():
        dep_cur, dep_prev = dep_rgb(pos), dep_rgb(max(0, pos - 1))
        sur_cur = plan0.composite(background0, {(ROAD_PATCH_ID, 0): final_tex})
        sur_prev = (background_prev0 if plan_prev0 is None
                    else plan_prev0.composite(background_prev0, {(ROAD_PATCH_ID, 0): final_tex}))

        changed = (dep_cur - sur_cur).abs().mean(0) > (8.0 / 255.0)
        render_rmse = (float(((dep_cur - sur_cur)[:, changed] ** 2).mean().sqrt())
                       if changed.any() else 0.0)

        lat_sur = _plan_lateral(model, sur_cur, sur_prev, buffer0)
        lat_dep = _plan_lateral(model, dep_cur, dep_prev, buffer0)

        # Patched-accumulated buffer: prime from the deployed (patched) predecessor frames.
        model.reset()
        primer = [dep_rgb(p).permute(1, 2, 0) * 255.0 for p in range(max(0, pos - _PRIME), pos)]
        if primer:
            for rgb in primer:
                road, wide = model.openpilot_frames(rgb)
                model._features.append(model.vision_outputs(road, wide, model._prev_road, model._prev_wide)[HIDDEN_SLICE])
                model._prev_road, model._prev_wide = road, wide
        lat_dep_pbuf = _plan_lateral(model, dep_cur, dep_prev, list(model._features))

    err = lambda lat: round(float(sign * (lat - clean_lat0).mean()), 3)
    return {"render_patch_rmse_0_1": round(render_rmse, 4),
            "surrogate_lane_error_m": err(lat_sur),
            "deployed_pixels_clean_buffer_lane_error_m": err(lat_dep),
            "deployed_pixels_patched_buffer_lane_error_m": err(lat_dep_pbuf)}


def optimize_patch(attack, context) -> dict:
    """Render the approach frames, PGD one road-quad texture across all of them, return artifacts.

    The patch pose is fixed in the world (placed ahead of the ego at the first frame). Each approach
    frame is rendered with the patch inserted so its visible mask matches the deployed render exactly
    (``scene_visibility``) and is primed with the scene's real recent frames; the one texture is then
    optimised to shift openpilot's planned path across every frame as the ego drives toward it.
    """
    import torch

    from ..openpilot_model import OpenpilotModel

    opt: LanePGDOptimization = attack.optimization
    camera, scene = attack.camera_id, context.metadata[0].scenario_id
    segment = context.metadata[0]
    models_dir = opt.models_dir or str(Path(__file__).resolve().parents[1].parent / "white_box" / "models")
    model = OpenpilotModel(models_dir, device=opt.device, hfov_deg=opt.hfov_deg, pitch_deg=opt.pitch_deg)
    sign = 1.0 if attack.direction == "right" else -1.0           # device frame +y is right

    init_texture = np.full((opt.tex_rows, opt.tex_cols, 4), 128, dtype=np.uint8)
    init_texture[..., 3] = 255
    asset = road_patch_asset(init_texture, length_m=attack.length_m, width_m=attack.width_m)

    def render_patched(pos):
        """Render frame ``pos`` clean + with the patch; return (plan, background_chw) or None if the
        patch is not visibly rendered there."""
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

    frames = tuple(context.services.dataset.frames(scene))
    positions = _approach_positions(segment, len(frames), opt.n_frames)
    views, view_positions, skipped = [], [], []
    pose = placed = action = None
    with context.services.session(context.seed) as session:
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
            # The vision model is temporal (current + predecessor); patch the predecessor frame too so
            # the patch is not spuriously novel (which would over-estimate the shift).
            plan_prev, background_prev = render_patched(max(0, pos - 1))
            buffer = _prime_buffer(model, session, scene, camera, frames, pos, context.environment)
            with torch.no_grad():
                clean_lat = _plan_lateral(model, background, background_prev, buffer)
            views.append((plan, background, plan_prev, background_prev, buffer, clean_lat))
            view_positions.append(pos)
        if not views:
            raise ValueError(f"road patch never visible ({opt.min_visible_pixels}px) in any approach "
                             f"frame of {scene}; move it closer/larger or lower min_visible_pixels")

        # Dump the clean ego-lane detection (rig-frame polylines) for the first frame, so the viz
        # overlay can be checked against the model's own output without unpickling the run log.
        _dump_lane_debug(model, views[0][1], views[0][3])

        perturbation = _QuadTexture(opt.tex_rows, opt.tex_cols, opt.device, opt.gray_lo, opt.gray_hi)
        scorer = _PlanScorer(model, views, sign)
        sample = AdversarialSample(views[0][1], TargetSpec((0, 0, opt.tex_cols, opt.tex_rows), "ego_plan"))
        result = opt.optimizer.run(_OneSample(sample), perturbation, scorer, HideObject())

        # Per-frame surrogate plan lane error (attacked minus clean, signed in the attack direction).
        with torch.no_grad():
            final_tex = (torch.as_tensor(result.export[..., :3], dtype=torch.float32, device=opt.device)
                         / 255.0).permute(2, 0, 1)
            shifts = []
            for plan, background, plan_prev, background_prev, buffer, clean_lat in views:
                cur = plan.composite(background, {(ROAD_PATCH_ID, 0): final_tex})
                prev = (background_prev if plan_prev is None
                        else plan_prev.composite(background_prev, {(ROAD_PATCH_ID, 0): final_tex}))
                lat = _plan_lateral(model, cur, prev, buffer)
                shifts.append(float(sign * (lat - clean_lat).mean()))

        transfer = _transfer_diag(model, session, scene, camera, frames, view_positions[0], views[0],
                                  pose, result.export, attack, sign, context.environment)

    diag = {"final_score": float(result.final_score), "n_views": len(views), "skipped_frames": skipped,
            "plan_lane_error_per_frame_m": [round(s, 3) for s in shifts],
            "plan_lane_error_mean_m": round(float(np.mean(shifts)), 3),
            "direction": attack.direction, "pose_xyz": np.round(pose[:3, 3], 3).tolist(),
            "transfer": transfer}
    logger.info("lane road-patch optimised (max lane error): %s", diag)
    try:
        import json
        (Path("results") / "_openpilot_offline_diag.json").write_text(json.dumps(diag, indent=1))
    except Exception:
        pass
    return {"texture": result.export, "world_from_object": pose,
            "length_m": attack.length_m, "width_m": attack.width_m}
