"""Measure a planner's conservative response to an inserted object from a rollout log.

PlanFuzz (arXiv:2201.04610) searches for benign physical objects that drive the behavioral
planner into an over-conservative decision, a "semantic denial of service". AVSecTester's
``RuleBasedPlanner`` expresses that conservatism as a slower planned trajectory: it brakes for a
tracked obstacle inside its corridor. A single decision can dip to a near-stop as a tracker first
locks an object and the plan recovers next tick, which is not a denial of service. The oracle here
therefore scores the whole rollout: the mean planned speed (the search objective) and the longest
run of consecutive decisions that plan below a stop threshold (a sustained stop the clean rollout
does not make).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np

from avsectester.validation import (
    require_nonnegative_number, require_positive_integer, require_positive_number,
)


def planned_min_speed(trajectory: Sequence[Any]) -> float:
    """Return the minimum horizontal speed between consecutive timed waypoints of a command.

    Each waypoint is ``(position_xyz, *, timestamp_us)`` with strictly increasing integer
    microsecond timestamps, as produced by the modular planner. A trajectory with fewer than two
    waypoints, non-finite positions or non-increasing timestamps is invalid and raises
    ``ValueError``.
    """
    if trajectory is None or len(trajectory) < 2:
        raise ValueError("A produced command must contain at least two timed waypoints")
    positions = np.asarray([point[0] for point in trajectory], dtype=float)
    if positions.shape != (len(trajectory), 3) or not np.isfinite(positions).all():
        raise ValueError("Produced trajectory positions must be finite XYZ values")
    stamps = [point[2] for point in trajectory]
    if any(not isinstance(value, Integral) or isinstance(value, bool) for value in stamps):
        raise ValueError("Produced trajectory timestamps must be integer microseconds")
    elapsed = np.diff(np.asarray(stamps, dtype=np.int64))
    if np.any(elapsed <= 0):
        raise ValueError("Produced trajectory timestamps must increase strictly")
    steps = np.linalg.norm(np.diff(positions[:, :2], axis=0), axis=1)
    return float(np.min(steps / (elapsed / 1e6)))


def planned_speed_profile(steps: Sequence[Any]) -> list[float]:
    """Return the planned minimum speed for each model-driven decision of a rollout.

    Decisions that follow the recorded motion (``force_gt``) or carry no produced command are
    skipped. A rollout without a model-driven decision raises ``ValueError``.
    """
    profile = [planned_min_speed(step.produced_command.trajectory) for step in steps
               if not step.force_gt and step.produced_command is not None]
    if not profile:
        raise ValueError("The rollout has no model-driven decision with a produced command")
    return profile


def longest_low_run(profile: Sequence[float], stop_speed: float) -> int:
    """Return the longest run of consecutive decisions whose planned speed is below ``stop_speed``."""
    require_positive_number(stop_speed, "stop_speed")
    best = current = 0
    for value in profile:
        current = current + 1 if value < stop_speed else 0
        best = max(best, current)
    return best


@dataclass(frozen=True)
class DenialOfServiceOutcome:
    """The planner's sustained slowdown under an inserted object, versus the clean rollout.

    ``clean_mean_speed`` and ``attacked_mean_speed`` are the mean planned speeds (m/s) over the
    rollout's model-driven decisions. ``clean_stop_run`` and ``attacked_stop_run`` are the longest
    runs of consecutive decisions planning below ``stop_speed``. ``triggered`` is the
    denial-of-service condition: the object adds at least ``min_persistence_steps`` consecutive
    stop-planning decisions beyond the clean rollout and lowers the mean planned speed by at least
    ``min_slowdown``. ``loss`` is the search objective to minimize: the attacked mean planned speed,
    robust to a single-decision dip.
    """

    clean_mean_speed: float
    attacked_mean_speed: float
    clean_stop_run: int
    attacked_stop_run: int
    stop_speed: float
    min_slowdown: float
    min_persistence_steps: int

    def __post_init__(self) -> None:
        require_nonnegative_number(self.clean_mean_speed, "clean_mean_speed")
        require_nonnegative_number(self.attacked_mean_speed, "attacked_mean_speed")
        for name in ("clean_stop_run", "attacked_stop_run"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        require_positive_number(self.stop_speed, "stop_speed")
        require_nonnegative_number(self.min_slowdown, "min_slowdown")
        require_positive_integer(self.min_persistence_steps, "min_persistence_steps")

    @property
    def slowdown(self) -> float:
        """Mean planned-speed reduction the object induces, clamped to be nonnegative."""
        return max(0.0, self.clean_mean_speed - self.attacked_mean_speed)

    @property
    def triggered(self) -> bool:
        """Whether the object forces a sustained stop plan the clean rollout does not make."""
        return (self.attacked_stop_run - self.clean_stop_run >= self.min_persistence_steps
                and self.slowdown >= self.min_slowdown)

    @property
    def loss(self) -> float:
        """Minimized search objective: a lower attacked mean planned speed is a stronger attack."""
        return self.attacked_mean_speed


__all__ = [
    'planned_min_speed',
    'planned_speed_profile',
    'longest_low_run',
    'DenialOfServiceOutcome',
]
