"""White-box optimization of the patch against a detector's confidence in the host vehicle."""
from __future__ import annotations

from dataclasses import replace
import logging
import random
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.nn import functional

from avsectester.attacks.optimization import (
    AdversarialSample, DataSource, HideLogOdds, SessionScorer,
)
from avsectester.data_types import TargetSpec

from .patch_rendering import (
    PatchView, TexturePerturbation, measure_color_response, spread_frames, view_patches,
)

if TYPE_CHECKING:
    from .offline import DetectorHidingOptimization


logger = logging.getLogger(__name__)


def _shifted(image: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
    """Move a CHW image by ``dx`` and ``dy`` pixels and repeat its border."""
    height, width = image.shape[-2:]
    ys = torch.arange(height, device=image.device, dtype=image.dtype) - dy
    xs = torch.arange(width, device=image.device, dtype=image.dtype) - dx
    grid = torch.stack(torch.broadcast_tensors(
        (2 * xs + 1)[None] / width - 1, (2 * ys + 1)[:, None] / height - 1), dim=-1)
    return functional.grid_sample(image[None], grid[None], padding_mode="border",
                                  align_corners=False)[0]


class _VariedTexture(TexturePerturbation):
    """Place the texture in the sample's image under its random changes."""

    def apply(self, sample: AdversarialSample, delta: torch.Tensor) -> torch.Tensor:
        change = sample.context
        texture = ((self.project(delta) - .5) * change["contrast"] + .5) * change["brightness"]
        height, width = self.size
        texture = _shifted(texture.clamp(0, 1), change["patch_dx"] * width,
                           change["patch_dy"] * height)
        image = change["view"].composite(texture)
        if change["image_dx"] or change["image_dy"]:
            image = _shifted(image, change["image_dx"], change["image_dy"])
        if change["noise_std"]:
            image = image + change["noise_std"] * torch.randn_like(image)
        return image.clamp(0, 1)


class _PatchViews(DataSource):
    """Captured training views with fresh random changes on each access."""

    def __init__(self, views: list[PatchView], options: DetectorHidingOptimization) -> None:
        self.views, self.options = views, options
        self._rng = random.Random(options.algorithm.seed)

    def __len__(self) -> int:
        return len(self.views)

    def __getitem__(self, index: int) -> AdversarialSample:
        view, options, rng = self.views[index], self.options, self._rng
        shift, reach = options.patch_shift, options.image_shift_px
        dx, dy = rng.randint(-reach, reach), rng.randint(-reach, reach)
        x0, y0, x1, y1 = view.host_box
        return AdversarialSample(
            view.black,
            TargetSpec((x0 + dx, y0 + dy, x1 + dx, y1 + dy), options.vehicle_label),
            {"view": view, "brightness": rng.uniform(*options.brightness),
             "contrast": rng.uniform(*options.contrast), "image_dx": dx, "image_dy": dy,
             "patch_dx": rng.uniform(-shift, shift), "patch_dy": rng.uniform(-shift, shift),
             "noise_std": options.noise_std})


def optimize_detector(attack, context, options: DetectorHidingOptimization) -> np.ndarray:
    """Optimize one texture over all configured cameras and training segments."""
    with context.services.session(context.seed) as session:
        descriptor = next((item for item in session.scorers() if item.id == options.scorer_id), None)
        if descriptor is None:
            raise ValueError(f"Unavailable detector scorer: {options.scorer_id!r}")
        if "images" not in descriptor.differentiable_inputs:
            raise ValueError(f"Scorer {options.scorer_id!r} must support image gradients")
        views: list[PatchView] = []
        captured = []
        for segment in context.segments:
            for frame in spread_frames(session, segment, options.samples_per_segment):
                for camera, view in view_patches(session, attack, segment, frame, attack.sensors,
                                                 context.environment).items():
                    if view is not None and view.visible_pixels >= options.min_visible_pixels:
                        views.append(view)
                        captured.append((segment, frame, camera))
        if not views:
            raise ValueError("No training view shows the patch with enough visible pixels")
        if attack.deployment == "world":
            # The color response belongs to the renderer, so the clearest view measures it for all.
            clearest = max(range(len(views)), key=lambda index: views[index].visible_pixels)
            response = measure_color_response(session, attack, *captured[clearest],
                                              context.environment, views[clearest])
            views = [replace(view, color_response=response) for view in views]
        context.report.set_value("training_views", len(views), unit="views",
                                 description="Camera images that the optimization uses.")
        scorer = SessionScorer(session, descriptor.id, require_grad=True,
                               input_format=descriptor.inputs["images"], device=options.device)
        objective = HideLogOdds(options.target_confidence)
        progress: list[dict[str, float]] = []

        def monitor(epoch: int, delta: torch.Tensor) -> None:
            texture = delta.detach()
            with torch.no_grad():
                scores = [float(scorer.target_scores(
                    view.composite(texture)[None],
                    [TargetSpec(view.host_box, options.vehicle_label)])[0]) for view in views]
            progress.append({"epoch": epoch, "mean_confidence": float(np.mean(scores)),
                             "max_confidence": max(scores)})
            logger.info("Detector optimization: %s", progress[-1])

        algorithm = options.algorithm
        perturbation = _VariedTexture(options.size, options.device, algorithm.seed)
        result = algorithm.run(_PatchViews(views, options), perturbation, scorer, objective,
                               monitor=monitor)
        context.report.set_table(
            "training_progress", progress,
            description="Host confidence over the training views without random changes.",
            columns={"epoch": "Completed epochs. 0 is the initial texture.",
                     "mean_confidence": "Mean host confidence (0-1).",
                     "max_confidence": "Largest host confidence (0-1)."})
        context.report.set_image("optimized_patch", result.export,
                                 description="Optimized patch texture.")
        return result.export
