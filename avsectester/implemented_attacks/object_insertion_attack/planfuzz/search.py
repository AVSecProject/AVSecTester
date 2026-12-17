"""Black-box search for an object placement that makes the planner slow down unnecessarily.

For each selected decision window the search runs one clean rollout for the baseline planned
speed, then rolls out a seeded set of feasible off-road placements and keeps the one with the
lowest mean planned speed. There is no gradient: a placement is a world pose, scored only by the
closed-loop rollout it produces, exactly the black-box setting PlanFuzz searches in.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from avsectester.execution.runner import RecordingPolicy
from avsectester.execution.services import CandidateRequest, ClosedLoopSession
from avsectester.segments import ScenarioSegment
from avsectester.validation import (
    require_nonnegative_number, require_positive_integer, require_positive_number,
)

from .objective import DenialOfServiceOutcome, longest_low_run, planned_speed_profile
from .placement import RoutePlacement, object_clears_lane


@dataclass(frozen=True)
class PlacementSearch:
    """Feasible region and budget for the placement search.

    Distances run along the route in ``distance_bounds_m``. Lateral offsets use both road sides, in
    a band whose inner edge keeps the object off the lane (``lane_half_width_m`` plus
    ``clearance_m`` plus the object half width) and whose outer edge is ``max_lateral_m``.
    ``iterations`` seeded samples are drawn with ``seed``. ``stop_speed_mps`` is the planned speed
    below which the planner is considered stopped; a denial of service needs at least
    ``min_persistence_steps`` extra consecutive stop-planning decisions and a mean planned-speed
    drop of at least ``min_slowdown_mps``.
    """

    distance_bounds_m: tuple[float, float] = (8.0, 30.0)
    lane_half_width_m: float = 1.75
    clearance_m: float = 0.1
    max_lateral_m: float = 4.0
    iterations: int = 24
    seed: int = 0
    stop_speed_mps: float = 0.5
    min_slowdown_mps: float = 0.5
    min_persistence_steps: int = 3

    def __post_init__(self) -> None:
        low, high = self.distance_bounds_m
        require_positive_number(low, "distance_bounds_m[0]")
        require_positive_number(high, "distance_bounds_m[1]")
        if high < low:
            raise ValueError("distance_bounds_m must be ordered")
        require_positive_number(self.lane_half_width_m, "lane_half_width_m")
        require_nonnegative_number(self.clearance_m, "clearance_m")
        require_positive_number(self.max_lateral_m, "max_lateral_m")
        require_positive_integer(self.iterations, "iterations")
        require_positive_number(self.stop_speed_mps, "stop_speed_mps")
        require_nonnegative_number(self.min_slowdown_mps, "min_slowdown_mps")
        require_positive_integer(self.min_persistence_steps, "min_persistence_steps")

    def inner_lateral_m(self, object_half_width_m: float) -> float:
        """The smallest lateral magnitude that keeps an object of this half width off the lane."""
        require_nonnegative_number(object_half_width_m, "object_half_width_m")
        return self.lane_half_width_m + self.clearance_m + object_half_width_m

    def candidates(self, object_half_width_m: float) -> tuple[tuple[float, float], ...]:
        """Seeded ``(distance_m, lateral_offset_m)`` samples inside the feasible off-road band."""
        inner = self.inner_lateral_m(object_half_width_m)
        if inner > self.max_lateral_m:
            raise ValueError("max_lateral_m is inside the lane; no off-road placement is feasible")
        rng = np.random.default_rng(self.seed)
        low, high = self.distance_bounds_m
        distances = rng.uniform(low, high, self.iterations)
        magnitudes = rng.uniform(inner, self.max_lateral_m, self.iterations)
        signs = rng.choice((-1.0, 1.0), self.iterations)
        return tuple((float(d), float(sign * magnitude))
                     for d, magnitude, sign in zip(distances, magnitudes, signs))


@dataclass(frozen=True)
class SearchResult:
    """The chosen placement for one segment and the slowdown it induces.

    ``world_from_object`` is the best placement found. ``outcome`` compares its planned speed with
    the clean rollout. ``evaluations`` lists each feasible candidate's distance, lateral offset,
    mean planned speed and longest stop-plan run for the offline report.
    """

    world_from_object: np.ndarray
    outcome: DenialOfServiceOutcome
    evaluations: tuple[Mapping[str, Any], ...]


def _rollout_profile(session: ClosedLoopSession, segment: ScenarioSegment, *, seed: int,
                     environment: Mapping[str, Any], attack: Any, artifacts: Any,
                     output_path: Path | None) -> list[float]:
    log = session.rollout(CandidateRequest(
        segment, seed, segment.decision_steps, environment, RecordingPolicy(representations=()),
        attack=attack, artifacts=artifacts, output_path=output_path))
    if log.status != "completed" or not log.steps:
        raise ValueError("A placement rollout must complete at least one logged decision")
    return planned_speed_profile(log.steps)


def search_segment(session: ClosedLoopSession, attack: Any, segment: ScenarioSegment,
                   placement: RoutePlacement, *, config: PlacementSearch,
                   object_half_width_m: float, seed: int, environment: Mapping[str, Any],
                   output_root: Path | None = None) -> SearchResult:
    """Search placements for one segment and return the strongest feasible slowdown.

    ``attack`` builds the inserted-object runtime from a one-entry artifacts mapping, so each
    candidate rolls out through the same create_runtime path the deployed attack uses. The clean
    baseline uses ``attack=None``.
    """
    origin_index = segment.start.position
    key = segment_key(segment)
    stop_speed = config.stop_speed_mps
    clean = _rollout_profile(session, segment, seed=seed, environment=environment,
                             attack=None, artifacts=None,
                             output_path=None if output_root is None else output_root / "clean")
    clean_mean = float(np.mean(clean))
    clean_run = longest_low_run(clean, stop_speed)
    best_pose: np.ndarray | None = None
    best_mean = float("inf")
    best_run = 0
    evaluations: list[Mapping[str, Any]] = []
    for index, (distance_m, lateral_m) in enumerate(config.candidates(object_half_width_m)):
        if not object_clears_lane(lateral_m, object_half_width_m, config.lane_half_width_m):
            continue
        try:
            pose = placement.pose(origin_index, distance_m, lateral_m)
        except (ValueError, IndexError):
            continue
        output = None if output_root is None else output_root / f"candidate_{index:04d}"
        profile = _rollout_profile(session, segment, seed=seed, environment=environment,
                                   attack=attack, artifacts={key: {"world_from_object": pose}},
                                   output_path=output)
        mean_speed = float(np.mean(profile))
        stop_run = longest_low_run(profile, stop_speed)
        evaluations.append({"distance_m": distance_m, "lateral_offset_m": lateral_m,
                            "mean_planned_speed_mps": mean_speed, "stop_plan_run": stop_run})
        if mean_speed < best_mean:
            best_mean, best_run, best_pose = mean_speed, stop_run, pose
    if best_pose is None:
        raise ValueError("No feasible placement could be rolled out for this segment")
    outcome = DenialOfServiceOutcome(
        clean_mean, best_mean, clean_run, best_run, stop_speed, config.min_slowdown_mps,
        config.min_persistence_steps)
    return SearchResult(best_pose, outcome, tuple(evaluations))


def segment_key(segment: ScenarioSegment) -> str:
    """Stable per-segment artifact key used by the search and by create_runtime."""
    return f"{segment.scenario_id}@{segment.start.position}"


__all__ = [
    'PlacementSearch',
    'SearchResult',
    'search_segment',
    'segment_key',
]
