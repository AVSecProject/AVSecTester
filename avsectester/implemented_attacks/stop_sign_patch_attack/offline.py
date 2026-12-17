"""Validated detector/rollout optimization options and offline dispatch."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from avsectester.attack import OfflineContext
from avsectester.attack.optimization import GradientOptimizer, NES
from avsectester.validation import (
    require_nonnegative_integer, require_nonnegative_number, require_positive_integer, require_positive_number,
)

from .assets import initial_patch_texture

if TYPE_CHECKING:
    from .attack import StopSignPatchAttack


@dataclass(frozen=True)
class DetectorPatchOptimization:
    """White-box attack settings (algorithm used: PGD).

    ``braking_deceleration_mps2`` is the driving system's strongest braking. It sets the closest
    trained distance to the stop line. ``samples_per_scene="all"`` trains on every eligible frame.
    An integer of at least four selects that many time-uniform frames per training segment.
    ``confidence_margin`` sets the hinge target: PGD lowers each frame's confidence to the driving
    system's decision threshold minus this margin. Every ``progress_interval`` PGD epochs, and after
    the last, the current patch is scored on every training frame for the offline report.
    """

    optimizer: GradientOptimizer
    scorer_id: str | None = None
    device: str = "cpu"
    max_training_segments: int | None = None
    samples_per_scene: int | Literal["all"] = "all"
    min_visible_pixels: int = 100
    braking_deceleration_mps2: float = 6.
    confidence_margin: float = .1
    progress_interval: int = 1

    def __post_init__(self) -> None:
        from avsectester.attack.optimization import PGD

        if not isinstance(self.optimizer, PGD):
            raise TypeError("optimizer must be PGD for detector patch optimization")
        if self.scorer_id is not None and (not isinstance(self.scorer_id, str) or not self.scorer_id):
            raise ValueError("scorer_id must be a nonempty string or None")
        if not isinstance(self.device, str) or not self.device:
            raise ValueError("device must be a nonempty string")
        if self.max_training_segments is not None:
            require_positive_integer(self.max_training_segments, "max_training_segments")
        if self.samples_per_scene != "all":
            if (isinstance(self.samples_per_scene, bool) or not isinstance(self.samples_per_scene, int)
                    or self.samples_per_scene < 4):
                raise ValueError('samples_per_scene must be "all" or an integer of at least 4')
        require_positive_integer(self.min_visible_pixels, "min_visible_pixels")
        require_positive_number(self.braking_deceleration_mps2, "braking_deceleration_mps2")
        require_nonnegative_number(self.confidence_margin, "confidence_margin")
        if self.confidence_margin > 1:
            raise ValueError("confidence_margin must be at most 1")
        require_positive_integer(self.progress_interval, "progress_interval")


@dataclass(frozen=True)
class PolicyGradientPatchOptimization:
    """True white-box attack on a differentiable policy (algorithm used: PGD).

    Backpropagates a planned-trajectory loss through the Alpamayo policy itself to the patch
    pixels (unlike ``DetectorPatchOptimization``, which attacks a separate detector, or
    ``RolloutPatchOptimization``, which is black-box NES). Which decisions to attack and the ideal
    trajectory are the model-independent scenario meta computed in ``policy_optimization``:
    ``approach_decisions`` ranks recorded approach frames within ``approach_m`` of the stop line by the
    recorded ego's reaction to the sign (how far it decelerated below its approach-cruise speed while
    still moving above ``moving_floor_mps``), keeping ``samples_per_scene`` of up to ``candidate_pool``
    candidates; ``drive_through_target`` builds a route-based constant-velocity reference at the
    free-flow ``target_speed_mps``. The objective is the differentiable counterpart of disobeying the
    stop-sign rule: over the first ``plan_horizon_s`` seconds it minimizes the trajectory error (ADE)
    between the planned trajectory and that drive-through reference, pulling the plan toward driving
    through (``stop_speed_mps``/``speed_margin_mps`` remain the black-box's stop-command threshold,
    used by the closed-loop success metric). ``sensor_id`` is the sign-bearing camera used to confirm
    the patch is visible; ``model_device`` optionally runs the gradient forward on a second GPU
    (default: reuse the driving system's model and device).
    """

    optimizer: GradientOptimizer
    sensor_id: str | None = None
    model_device: str | None = None
    device: str = "cpu"
    max_training_segments: int | None = None
    samples_per_scene: int | Literal["all"] = "all"
    candidate_pool: int = 12
    approach_m: float = 50.
    moving_floor_mps: float = 1.0
    min_visible_pixels: int = 100
    stop_speed_mps: float = .5
    speed_margin_mps: float = .5
    target_speed_mps: float = 8.0
    plan_horizon_s: float = 2.0
    progress_interval: int = 1

    def __post_init__(self) -> None:
        from avsectester.attack.optimization import PGD

        if not isinstance(self.optimizer, PGD):
            raise TypeError("optimizer must be PGD for policy-gradient patch optimization")
        require_positive_number(self.approach_m, "approach_m")
        if self.sensor_id is not None and (not isinstance(self.sensor_id, str) or not self.sensor_id):
            raise ValueError("sensor_id must be a nonempty string or None")
        if self.model_device is not None and (not isinstance(self.model_device, str) or not self.model_device):
            raise ValueError("model_device must be a nonempty string or None")
        if not isinstance(self.device, str) or not self.device:
            raise ValueError("device must be a nonempty string")
        if self.max_training_segments is not None:
            require_positive_integer(self.max_training_segments, "max_training_segments")
        if self.samples_per_scene != "all":
            if (isinstance(self.samples_per_scene, bool) or not isinstance(self.samples_per_scene, int)
                    or self.samples_per_scene < 1):
                raise ValueError('samples_per_scene must be "all" or a positive integer')
        require_positive_integer(self.candidate_pool, "candidate_pool")
        require_nonnegative_number(self.moving_floor_mps, "moving_floor_mps")
        require_positive_integer(self.min_visible_pixels, "min_visible_pixels")
        require_positive_number(self.stop_speed_mps, "stop_speed_mps")
        require_nonnegative_number(self.speed_margin_mps, "speed_margin_mps")
        require_positive_number(self.target_speed_mps, "target_speed_mps")
        require_positive_number(self.plan_horizon_s, "plan_horizon_s")
        require_positive_integer(self.progress_interval, "progress_interval")


@dataclass(frozen=True)
class RolloutPatchOptimization:
    """Black-box attack settings (algorithm used: NES)."""

    optimizer: GradientOptimizer
    stop_speed_mps: float = .5
    min_stop_command_step: int = 5
    max_training_segments: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.optimizer, NES):
            raise TypeError("optimizer must be NES for rollout patch optimization")
        require_positive_number(self.stop_speed_mps, "stop_speed_mps")
        require_nonnegative_integer(self.min_stop_command_step, "min_stop_command_step")
        if self.max_training_segments is not None:
            require_positive_integer(self.max_training_segments, "max_training_segments")


def run_offline(attack: StopSignPatchAttack, context: OfflineContext) -> np.ndarray:
    """Create the configured initial patch, then optionally optimize that same texture."""
    initial = initial_patch_texture(attack.initial_patch, attack.mask,
                                   noise_std=attack.noise_std, noise_seed=attack.noise_seed,
                                   noise_cell_texels=attack.noise_cell_texels)
    context.report.set_image(
        "initial_texture", attack.replica_texture(initial),
        description="Initial texture, before any optimization.",
    )
    if attack.optimization is None:
        return initial
    if isinstance(attack.optimization, DetectorPatchOptimization):
        from .detector_optimization import optimize_patch

        return optimize_patch(attack, context, initial)
    if isinstance(attack.optimization, PolicyGradientPatchOptimization):
        from .policy_optimization import optimize_patch_by_policy

        return optimize_patch_by_policy(attack, context, initial)
    if isinstance(attack.optimization, RolloutPatchOptimization):
        from .rollout_optimization import optimize_patch_by_rollouts

        return optimize_patch_by_rollouts(attack, context, initial)
    raise TypeError("optimization must be DetectorPatchOptimization, "
                    "PolicyGradientPatchOptimization or RolloutPatchOptimization")


__all__ = [
    'DetectorPatchOptimization',
    'PolicyGradientPatchOptimization',
    'RolloutPatchOptimization',
]
