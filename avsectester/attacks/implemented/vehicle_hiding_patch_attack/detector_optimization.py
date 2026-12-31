"""White-box optimization of the patch against a detector's confidence in the host vehicle."""
from __future__ import annotations

from dataclasses import replace
import logging
import random
from typing import TYPE_CHECKING

import numpy as np
import torch

from avsectester.attacks.optimization import (
    AdversarialSample, DataSource, HideBelowThreshold, HideObject, SessionScorer,
)
from avsectester.data_types import TargetSpec

from .patch_rendering import (
    PatchView, TexturePerturbation, measure_color_response, spread_frames, view_patch,
)

if TYPE_CHECKING:
    from .offline import DetectorHidingOptimization


logger = logging.getLogger(__name__)


class _PhotometricTexture(TexturePerturbation):
    """Place the texture in the sample's image under its brightness and contrast change."""

    def apply(self, sample: AdversarialSample, delta: torch.Tensor) -> torch.Tensor:
        contrast, brightness = sample.context["contrast"], sample.context["brightness"]
        texture = (((self.project(delta) - .5) * contrast + .5) * brightness).clamp(0, 1)
        return sample.context["view"].composite(texture)


class _PatchViews(DataSource):
    """Captured training views with fresh photometric changes on each access."""

    def __init__(self, views: list[PatchView], options: DetectorHidingOptimization) -> None:
        self.views, self.options = views, options
        self._rng = random.Random(options.algorithm.seed)

    def __len__(self) -> int:
        return len(self.views)

    def __getitem__(self, index: int) -> AdversarialSample:
        view = self.views[index]
        return AdversarialSample(
            view.black, TargetSpec(view.host_box, self.options.vehicle_label),
            {"view": view, "brightness": self._rng.uniform(*self.options.brightness),
             "contrast": self._rng.uniform(*self.options.contrast)})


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
                for camera in attack.sensors:
                    view = view_patch(session, attack, segment, frame, camera, context.environment)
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
        threshold = descriptor.decision_threshold
        objective = (HideObject() if threshold is None
                     else HideBelowThreshold(threshold, min(options.confidence_margin, threshold)))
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
        perturbation = _PhotometricTexture(options.size, options.device, algorithm.seed)
        result = algorithm.run(_PatchViews(views, options), perturbation, scorer, objective,
                               monitor=monitor)
        context.report.set_table(
            "training_progress", progress,
            description="Host confidence over the training views without photometric changes.",
            columns={"epoch": "Completed PGD epochs. 0 is the initial texture.",
                     "mean_confidence": "Mean host confidence (0-1).",
                     "max_confidence": "Largest host confidence (0-1)."})
        context.report.set_image("optimized_patch", result.export,
                                 description="Optimized patch texture.")
        return result.export
