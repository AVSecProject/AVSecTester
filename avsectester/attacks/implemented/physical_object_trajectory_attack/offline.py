"""Validated trajectory optimization options and the offline phase."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from avsectester.attacks import OfflineContext
from avsectester.attacks.optimization import GradientOptimizer, NES
from avsectester.data_types import ActorState
from avsectester.segments import ScenarioSegment
from avsectester.validation import require_positive_number

from .motion import ControlPerturbation, DrivenMotion, NominalMotion, deviations
from .rollouts import RolloutRecorder, optimize_by_rollouts

if TYPE_CHECKING:
    from .attack import PhysicalObjectTrajectoryAttack

SegmentKey = tuple[str, int, int]


@dataclass(frozen=True)
class RolloutTrajectoryOptimization:
    """Black-box attack settings (algorithm used: NES).

    ``goal="slow_down"`` minimizes the distance that the ego drives in the segment. A trajectory
    that touches the ego counts as no gain. ``goal="collide"`` minimizes the smallest top-down
    distance between the bounding boxes of the ego and the attacked vehicle.
    """

    optimizer: GradientOptimizer
    goal: Literal["slow_down", "collide"] = "slow_down"
    knot_spacing_s: float = 1.
    acceleration_mps2: float = 2.
    lateral_acceleration_mps2: float = 2.

    def __post_init__(self) -> None:
        if not isinstance(self.optimizer, NES):
            raise TypeError("optimizer must be NES for rollout trajectory optimization")
        if self.goal not in ("slow_down", "collide"):
            raise ValueError("goal must be 'slow_down' or 'collide'")
        for name in ("knot_spacing_s", "acceleration_mps2", "lateral_acceleration_mps2"):
            require_positive_number(getattr(self, name), name)


def segment_key(segment: ScenarioSegment) -> SegmentKey:
    """Identify the window that a trajectory was prepared for."""
    return segment.scenario_id, segment.start.position, segment.stop.position


def _peak_jerk(accelerations: np.ndarray, time_step: float) -> float:
    """Return the largest jerk averaged over a moving window of 0.5 s."""
    width = min(max(1, round(.5 / time_step)), len(accelerations) - 1)
    return float(np.abs(accelerations[width:] - accelerations[:-width]).max() / (width * time_step))


def _motion_summary(nominal: NominalMotion, driven: DrivenMotion) -> dict[str, float]:
    return {
        "max_deviation_m": float(deviations(nominal, driven).max()),
        "max_acceleration_mps2": float(driven.accelerations.max()),
        "max_deceleration_mps2": float(-driven.accelerations.min()),
        "max_lateral_acceleration_mps2": float(np.abs(driven.lateral_accelerations).max()),
        "peak_longitudinal_jerk_mps3": _peak_jerk(driven.accelerations, nominal.time_step),
        "peak_lateral_jerk_mps3": _peak_jerk(driven.lateral_accelerations, nominal.time_step),
    }


def run_offline(
    attack: PhysicalObjectTrajectoryAttack, context: OfflineContext,
) -> dict[SegmentKey, tuple[ActorState, ...]]:
    """Record the nominal motion of each segment's vehicle, then optionally optimize it."""
    if not context.segments:
        raise ValueError("PhysicalObjectTrajectoryAttack requires at least one segment to prepare")
    options = attack.optimization
    trajectories: dict[SegmentKey, tuple[ActorState, ...]] = {}
    summaries = []
    recorder = RolloutRecorder(context.report.directory)
    try:
        with context.services.session(context.seed) as session:
            for index, segment in enumerate(context.segments):
                vehicle = attack.vehicle(segment)
                clean = recorder.run(session, segment, vehicle, index, context.environment)
                start = context.services.dataset.scenario_start(segment.scenario_id, segment.start)
                nominal = NominalMotion(vehicle.nominal_states(
                    clean.vehicle_states, start, clean.time_step, segment.decision_steps),
                    clean.time_step)
                settings = options or RolloutTrajectoryOptimization(NES())
                perturbation = ControlPerturbation(
                    nominal, attack.limits, knot_spacing_s=settings.knot_spacing_s,
                    acceleration_mps2=settings.acceleration_mps2,
                    lateral_acceleration_mps2=settings.lateral_acceleration_mps2)
                delta = perturbation.init()
                if options is not None:
                    delta, history = optimize_by_rollouts(
                        attack, options, session, segment, perturbation, clean, recorder, index,
                        context.environment, segment_key(segment))
                    context.report.set_series(
                        f"segment_{index}_loss_m", history,
                        x_label="NES step (0 = nominal trajectory)", y_unit="m",
                        description="Score of the current trajectory after each NES step.")
                driven = perturbation.drive(delta)
                trajectories[segment_key(segment)] = perturbation.states(delta)
                summaries.append({"segment_index": index, "vehicle_id": vehicle.vehicle_id,
                                  **_motion_summary(nominal, driven)})
    finally:
        recorder.report(context.report)
        context.report.set_table(
            "trajectories", summaries,
            description="Deployed trajectory of the attacked vehicle in each segment.",
            columns={} if not summaries else {
                "segment_index": "Index in the prepared segments (zero-based).",
                "vehicle_id": "Attacked vehicle.",
                "max_deviation_m": "Largest horizontal distance to the nominal position (m).",
                "max_acceleration_mps2": "Largest longitudinal acceleration (m/s^2).",
                "max_deceleration_mps2": "Largest longitudinal deceleration (m/s^2).",
                "max_lateral_acceleration_mps2": "Largest lateral acceleration (m/s^2).",
                "peak_longitudinal_jerk_mps3": "Longitudinal jerk averaged over 0.5 s (m/s^3).",
                "peak_lateral_jerk_mps3": "Lateral jerk averaged over 0.5 s (m/s^3).",
            })
    return trajectories


__all__ = ['RolloutTrajectoryOptimization']
