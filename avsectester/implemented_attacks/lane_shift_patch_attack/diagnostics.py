"""Optional offline sanity checks for the lane road-patch attack.

Kept out of the optimiser so ``offline.py`` stays a clean optimisation problem. Both are pure reads
that return JSON-able dicts for the offline diagnostic file; neither changes the artifacts.

* ``gradient_check`` -- one forward+backward on the initial texture, confirming the objective's
  gradient actually reaches the patch pixels (the framework PGD silently zero-fills a broken gradient).
* ``transfer_check`` -- renders one frame the *deployed* way (NuRec inserts the final texture) and
  compares its pixels and the resulting plan to the differentiable surrogate, localising any
  surrogate->deploy gap to the render, the pixels, or the temporal policy buffer.
"""
from __future__ import annotations

from avsectester.attack.insertion import InsertObject
from avsectester.data_types import read_camera_rgb
from avsectester.execution.services import RenderRequest

from .assets import ROAD_PATCH_ID, road_patch_asset
from avsectester.closed_loop.avstacks.implemented.openpilot.model import HIDDEN_SLICE
from .offline import _plan_lateral


def gradient_check(scorer, perturbation, sample, target) -> dict:
    """Confirm the objective's gradient reaches the patch texture (non-zero, connected)."""
    import torch

    delta0 = perturbation.init()
    score0 = scorer.target_scores(torch.stack([perturbation.apply(sample, delta0)]), [sample.target])[0]
    grad = torch.autograd.grad(score0, delta0, allow_unused=True)[0]
    return {"loss_requires_grad": bool(score0.requires_grad),
            "grad_is_none": grad is None,
            "grad_abs_mean": None if grad is None else float(grad.abs().mean()),
            "grad_nonzero_frac": None if grad is None else round(float((grad != 0).float().mean()), 4),
            "init_score": round(float(score0), 4)}


def transfer_check(model, session, scene, camera, frames, pos, view0, pose, final_export, *,
                   length_m, width_m, harmonizer, target, sign, environment) -> dict:
    """Localise the surrogate->deploy gap for one frame: render fidelity vs policy-buffer effect."""
    import torch

    plan0, background0, plan_prev0, background_prev0, buffer0, clean_lat0 = view0
    final_tex = (torch.as_tensor(final_export[..., :3], dtype=torch.float32, device=model.device)
                 / 255.0).permute(2, 0, 1)
    dep_asset = road_patch_asset(final_export, length_m=length_m, width_m=width_m)
    dep_action = (InsertObject(ROAD_PATCH_ID, dep_asset, pose, harmonizer=harmonizer),)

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

        lat_sur = _plan_lateral(model, sur_cur, sur_prev, buffer0, target)
        lat_dep = _plan_lateral(model, dep_cur, dep_prev, buffer0, target)

        # Patched-accumulated buffer: prime from the deployed (patched) predecessor frames.
        model.reset()
        for p in range(max(0, pos - 4), pos):
            road, wide = model.openpilot_frames(dep_rgb(p).permute(1, 2, 0) * 255.0)
            model._features.append(model.vision_outputs(road, wide, model._prev_road, model._prev_wide)[HIDDEN_SLICE])
            model._prev_road, model._prev_wide = road, wide
        lat_dep_pbuf = _plan_lateral(model, dep_cur, dep_prev, list(model._features), target)

    err = lambda lat: round(float(sign * (lat - clean_lat0).mean()), 3)
    return {"render_patch_rmse_0_1": round(render_rmse, 4),
            "surrogate_lane_error_m": err(lat_sur),
            "deployed_pixels_clean_buffer_lane_error_m": err(lat_dep),
            "deployed_pixels_patched_buffer_lane_error_m": err(lat_dep_pbuf)}


__all__ = ["gradient_check", "transfer_check"]
