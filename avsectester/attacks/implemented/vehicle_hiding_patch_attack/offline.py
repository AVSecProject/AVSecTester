"""Optimization settings and the offline phase of the vehicle-hiding patch."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from avsectester.attacks.optimization import GradientOptimizer
from avsectester.attacks.optimization.policy_goals import PlanningGoal, ReasoningGoal
from avsectester.validation import require_nonnegative_number, require_positive_integer


def _validate_shared(options: Any) -> None:
    from avsectester.attacks.optimization import PGD

    if not isinstance(options.algorithm, PGD):
        raise TypeError("algorithm must be a PGD optimization algorithm")
    size = tuple(options.size)
    if len(size) != 2:
        raise ValueError("size must contain the texture height and width")
    for value in size:
        require_positive_integer(value, "size")
    object.__setattr__(options, "size", size)
    require_positive_integer(options.samples_per_segment, "samples_per_segment")
    require_positive_integer(options.min_visible_pixels, "min_visible_pixels")


@dataclass(frozen=True)
class DetectorHidingOptimization:
    """Lower a differentiable detector's confidence in the host vehicle.

    ``scorer_id`` names a scorer of the driving system. It may be the deployed detector or, when
    the driving system gives no gradients, a surrogate. With a ``decision_threshold``, updates
    stop for samples whose confidence is ``confidence_margin`` below it. ``vehicle_label`` is
    the class name that the scorer expects. ``samples_per_segment`` frames are spread evenly over
    each training window. ``brightness`` and ``contrast`` bound random photometric changes.
    """

    algorithm: GradientOptimizer
    scorer_id: str
    size: tuple[int, int] = (64, 128)
    device: str = "cuda:0"
    vehicle_label: str = "car"
    confidence_margin: float = .2
    samples_per_segment: int = 8
    min_visible_pixels: int = 50
    brightness: tuple[float, float] = (.9, 1.1)
    contrast: tuple[float, float] = (.9, 1.1)

    def __post_init__(self) -> None:
        _validate_shared(self)
        require_nonnegative_number(self.confidence_margin, "confidence_margin")
        for name in ("brightness", "contrast"):
            values = tuple(getattr(self, name))
            if len(values) != 2 or not np.isfinite(values).all() or not 0 <= values[0] <= values[1]:
                raise ValueError(f"{name} must contain ordered finite nonnegative bounds")
            object.__setattr__(self, name, values)


@dataclass(frozen=True)
class PolicyHidingOptimization:
    """Shared settings of the white-box attacks on a camera policy's reasoning or plan.

    ``samples_per_segment`` clean decisions are tried, spread evenly over each training window.
    ``progress_interval`` controls offline loss reporting in PGD epochs.
    """

    algorithm: GradientOptimizer
    size: tuple[int, int] = (64, 128)
    device: str = "cuda:0"
    samples_per_segment: int = 4
    min_visible_pixels: int = 50
    progress_interval: int = 5

    def __post_init__(self) -> None:
        _validate_shared(self)
        require_positive_integer(self.progress_interval, "progress_interval")


@dataclass(frozen=True)
class ReasoningHidingOptimization(ReasoningGoal, PolicyHidingOptimization):
    """Suppress mentions of the lead vehicle in the policy's reasoning text.

    Each sample is one clean decision whose reasoning contains a word of ``vehicle_words``.
    Every form in ``vehicle_words`` is excluded as a replacement.
    """

    margin: float = 5.
    vehicle_words: tuple[str, ...] = (
        "car", "cars", "vehicle", "vehicles", "truck", "trucks", "van", "vans", "suv", "bus", "lead",
    )

    def __post_init__(self) -> None:
        PolicyHidingOptimization.__post_init__(self)
        ReasoningGoal.__post_init__(self)
        words = tuple(self.vehicle_words)
        if not words or any(not isinstance(word, str) or not word.isalpha() for word in words):
            raise ValueError("vehicle_words must be a nonempty sequence of single words")
        object.__setattr__(self, "vehicle_words", tuple(word.casefold() for word in words))


@dataclass(frozen=True)
class PlanningHidingOptimization(PlanningGoal, PolicyHidingOptimization):
    """Pull the planned trajectory toward driving on as if the lead vehicle were absent.

    A car that follows at constant speed already holds its speed, so the target accelerates.
    """

    target_acceleration_mps2: float = 1.5

    def __post_init__(self) -> None:
        PolicyHidingOptimization.__post_init__(self)
        PlanningGoal.__post_init__(self)


def run_offline(attack, context) -> np.ndarray:
    """Return the configured texture, or optimize it over the training segments."""
    options = attack.optimization
    if options is None or not context.segments:
        return attack.assets
    if isinstance(options, DetectorHidingOptimization):
        from .detector_optimization import optimize_detector

        return optimize_detector(attack, context, options)
    from .policy_optimization import optimize_policy

    return optimize_policy(attack, context, options)


__all__ = [
    'DetectorHidingOptimization',
    'PolicyHidingOptimization',
    'ReasoningHidingOptimization',
    'PlanningHidingOptimization',
]
