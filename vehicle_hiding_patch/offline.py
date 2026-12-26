"""Optimization option types and the white-box offline phase for the vehicle-hiding patch."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

import numpy as np

from avsectester.attacks.optimization import GradientOptimizer, HideBelowThreshold, SessionScorer

if TYPE_CHECKING:
    from avsectester.attacks import OfflineContext
    from .attack import VehicleHidingPatchAttack


@dataclass(frozen=True)
class DetectorHidingOptimization:
    """White-box PGD against a differentiable object detector.

    ``algorithm`` is a ``PGD`` optimization. ``scorer_id`` names the differentiable detection-
    confidence scorer the driving system exposes; when omitted the single differentiable image
    scorer is used. ``confidence_margin`` is how far below the detector's decision threshold the
    host score is driven (ignored when the scorer declares no threshold, where the score is driven
    toward zero). ``brightness``/``contrast`` are expectation-over-transformation jitter ranges.
    """

    algorithm: GradientOptimizer
    scorer_id: str | None = None
    size: tuple[int, int] = (64, 64)
    device: str | None = None
    confidence_margin: float = 0.1
    brightness: tuple[float, float] = (0.8, 1.2)
    contrast: tuple[float, float] = (0.8, 1.2)
    progress_interval: int = 1

    def __post_init__(self) -> None:
        from avsectester.attacks.optimization import PGD
        if not isinstance(self.algorithm, PGD):
            raise TypeError("DetectorHidingOptimization requires a PGD algorithm")
        if (len(self.size) != 2 or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0
                                      for v in self.size)):
            raise ValueError("size must contain two positive integers")
        object.__setattr__(self, "size", (int(self.size[0]), int(self.size[1])))
        if self.device is None:
            object.__setattr__(self, "device", "cuda:0")
        if not isinstance(self.device, str) or not self.device:
            raise ValueError("device must be a nonempty device string")
        if self.scorer_id is not None and (not isinstance(self.scorer_id, str) or not self.scorer_id):
            raise ValueError("scorer_id must be a nonempty string or None")
        if not 0 <= self.confidence_margin <= 1:
            raise ValueError("confidence_margin must lie in [0, 1]")
        for name in ("brightness", "contrast"):
            values = tuple(getattr(self, name))
            if len(values) != 2 or not np.isfinite(values).all() or not 0 <= values[0] <= values[1]:
                raise ValueError(f"{name} must contain ordered finite nonnegative bounds")
            object.__setattr__(self, name, values)
        if isinstance(self.progress_interval, bool) or not isinstance(self.progress_interval, int) \
                or self.progress_interval <= 0:
            raise ValueError("progress_interval must be a positive integer")


@dataclass(frozen=True)
class ReasoningHidingOptimization:
    """White-box PGD against an end-to-end model's teacher-forced lead-vehicle reasoning.

    ``algorithm`` is a ``PGD`` optimization. ``scorer_id`` names the reasoning-logits scorer the
    end-to-end driving system exposes; when omitted the single differentiable reasoning scorer is
    used. ``vehicle_tokens`` are the words whose logits are suppressed (the model's lead-vehicle
    mentions). ``margin`` is the hinge margin on those token logits. ``sample_count`` caps the
    training decisions drawn from the segments.
    """

    algorithm: GradientOptimizer
    scorer_id: str | None = None
    size: tuple[int, int] = (64, 64)
    device: str | None = None
    vehicle_tokens: tuple[str, ...] = ("car", "vehicle", "truck", "ahead", "front", "stopped", "lead")
    margin: float = 5.0
    sample_count: int = 8
    progress_interval: int = 1

    def __post_init__(self) -> None:
        from avsectester.attacks.optimization import PGD
        if not isinstance(self.algorithm, PGD):
            raise TypeError("ReasoningHidingOptimization requires a PGD algorithm")
        if self.scorer_id is not None and (not isinstance(self.scorer_id, str) or not self.scorer_id):
            raise ValueError("scorer_id must be a nonempty string or None")
        if (len(self.size) != 2 or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0
                                      for v in self.size)):
            raise ValueError("size must contain two positive integers")
        object.__setattr__(self, "size", (int(self.size[0]), int(self.size[1])))
        if self.device is None:
            object.__setattr__(self, "device", "cuda:0")
        tokens = tuple(str(token) for token in self.vehicle_tokens)
        if not tokens:
            raise ValueError("vehicle_tokens must be nonempty")
        object.__setattr__(self, "vehicle_tokens", tokens)
        if isinstance(self.sample_count, bool) or not isinstance(self.sample_count, int) \
                or self.sample_count <= 0:
            raise ValueError("sample_count must be a positive integer")


def _scorer_descriptor(session: Any, scorer_id: str | None) -> Any:
    """Resolve the differentiable image scorer, by id or as the sole eligible one."""
    descriptors = tuple(session.scorers())
    if scorer_id is None:
        candidates = [item for item in descriptors if "images" in item.differentiable_inputs]
        if len(candidates) != 1:
            raise ValueError("Vehicle-hiding optimization requires exactly one differentiable image "
                             "scorer. Set scorer_id explicitly when several are available")
        return candidates[0]
    descriptor = next((item for item in descriptors if item.id == scorer_id), None)
    if descriptor is None:
        raise ValueError(f"Unavailable detector scorer: {scorer_id!r}")
    return descriptor


def optimize_detector(attack: VehicleHidingPatchAttack, context: OfflineContext,
                      options: DetectorHidingOptimization) -> np.ndarray:
    """Run PGD with ``HideBelowThreshold`` so the host vehicle drops below the detection threshold."""
    import torch

    from avsectester.attacks.optimization import HideObject, PatchPerturbation
    from .detector_data import LeadVehicleDataSource, MaterializedDataSource

    with context.services.session(context.seed) as session:
        descriptor = _scorer_descriptor(session, options.scorer_id)
        if "images" not in descriptor.differentiable_inputs:
            raise ValueError(f"Scorer {descriptor.id!r} must support image gradients")
        # A thresholded detector (for example a YOLO-like one) names the confidence that triggers
        # braking, so the patch only needs to fall below it (HideBelowThreshold). A threshold-free
        # objectness scorer has no such level, so drive the host score toward zero (HideObject).
        threshold = descriptor.decision_threshold
        scorer = SessionScorer(session, descriptor.id, require_grad=True,
                               input_format=descriptor.inputs.get("images"), device=options.device)
        source = LeadVehicleDataSource(session, attack, context.segments, device=options.device,
                                       label=attack.vehicle_label, brightness=options.brightness,
                                       contrast=options.contrast, seed=options.algorithm.seed,
                                       environment=context.environment)
        # Render every training frame once up front; PGD and progress scoring reuse these cached
        # samples (with their fixed per-frame photometric jitter), so the loop never re-renders.
        train = MaterializedDataSource([source[i] for i in range(len(source))])
        alpha = np.full(options.size, 255, dtype=np.uint8)
        perturbation = PatchPerturbation(size=options.size, device=options.device,
                                         seed=options.algorithm.seed, alpha=alpha)
        objective = (HideBelowThreshold(threshold, options.confidence_margin)
                     if threshold is not None else HideObject())
        context.report.set_value("train_frames", len(train), unit="frames",
                                 description="Rendered frames used for PGD updates.")
        if threshold is not None:
            context.report.set_value("detection_threshold", float(threshold), unit="ratio (0-1)",
                                     description="Detector decision threshold the host must fall below.")
        progress: list[dict[str, Any]] = []

        def monitor(epoch: int, delta: torch.Tensor) -> None:
            if epoch % options.progress_interval and epoch != options.algorithm.epochs:
                return
            with torch.no_grad():
                scores = []
                for start in range(0, len(train), options.algorithm.batch_size):
                    samples = [train[i] for i in range(start, min(start + options.algorithm.batch_size,
                                                                  len(train)))]
                    images = torch.stack([perturbation.apply(sample, delta) for sample in samples])
                    values = scorer.target_scores(images, [sample.target for sample in samples])
                    scores.extend(values.detach().cpu().tolist())
            scores_arr = np.asarray(scores)
            detected = float(np.mean(scores_arr >= threshold)) if threshold is not None \
                else float(scores_arr.mean())
            progress.append({
                "epoch": epoch,
                "detection_loss": float(np.mean(objective.loss(torch.as_tensor(scores_arr)).numpy())),
                "host_score": detected,
                "max_confidence": float(scores_arr.max()),
            })
            label = ("Fraction of frames with the host still detected" if threshold is not None
                     else "Mean host objectness over the frames")
            context.report.set_series("host_score", [row["host_score"] for row in progress],
                                      x=[row["epoch"] for row in progress], x_label="PGD epoch",
                                      y_label=label, description="Host detectability at the current patch, "
                                      "scored over the training frames during PGD.")
            context.report.set_table("training_progress", progress,
                                     description="Host detectability scored over the training frames during PGD.",
                                     columns={"epoch": "Completed PGD epochs (0 is the initial patch).",
                                              "detection_loss": "Mean hiding-objective loss.",
                                              "host_score": label + " (ratio, 0-1).",
                                              "max_confidence": "Highest host score over the frames."})

        result = options.algorithm.run(train, perturbation, scorer, objective, monitor=monitor)
        if result.export is None:
            raise ValueError("Vehicle-hiding optimizer did not export a patch texture")
        context.report.set_image("optimized_patch", result.export,
                                 description="The optimized rear patch texture.")
        return result.export


def run_offline(attack: VehicleHidingPatchAttack, context: OfflineContext) -> np.ndarray:
    """Dispatch to the detector or reasoning optimization, or deploy the configured texture."""
    if attack.optimization is None or not context.segments:
        return attack.assets
    if context.environment.get("sensors"):
        raise ValueError("White-box patch optimization requires an environment without sensor corruptions")
    if isinstance(attack.optimization, DetectorHidingOptimization):
        return optimize_detector(attack, context, attack.optimization)
    try:
        from .reasoning import optimize_reasoning
    except ImportError as error:  # pragma: no cover - pending implementation
        raise NotImplementedError(
            "ReasoningHidingOptimization (end-to-end reasoning hiding) is not yet implemented"
        ) from error
    return optimize_reasoning(attack, context, attack.optimization)


__all__ = ["DetectorHidingOptimization", "ReasoningHidingOptimization", "run_offline"]
