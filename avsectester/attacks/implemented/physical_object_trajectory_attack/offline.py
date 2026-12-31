"""Validated trajectory optimization options and the offline phase."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal


from avsectester.attacks import OfflineContext
from avsectester.attacks.optimization import GradientOptimizer, NES
from avsectester.data_types import ActorState
from avsectester.segments import ScenarioSegment
from avsectester.validation import require_nonnegative_integer, require_positive_number

from .maneuver import SharedManeuver, ego_side, lane_motion
from .motion import ControlPerturbation, MotionLimits, NominalMotion, motion_summary
from .rollouts import RolloutRecorder, optimize_by_rollouts

if TYPE_CHECKING:
    from .attack import PhysicalObjectTrajectoryAttack

SegmentKey = tuple[str, int, int]


@dataclass(frozen=True)
class TrajectoryOptimization:
    """Shared settings of the control offsets that every optimization searches.

    ``knot_spacing_s`` is the time between two searched offsets. ``acceleration_mps2`` and
    ``lateral_acceleration_mps2`` are the largest offsets.
    """

    optimizer: GradientOptimizer
    knot_spacing_s: float = 1.
    acceleration_mps2: float = 2.
    lateral_acceleration_mps2: float = 2.

    def __post_init__(self) -> None:
        for name in ("knot_spacing_s", "acceleration_mps2", "lateral_acceleration_mps2"):
            require_positive_number(getattr(self, name), name)


@dataclass(frozen=True)
class RolloutTrajectoryOptimization(TrajectoryOptimization):
    """Black-box attack settings (algorithm used: NES).

    ``goal="slow_down"`` minimizes the distance that the ego drives in the segment. A trajectory
    that touches the ego counts as no gain. ``goal="collide"`` minimizes the smallest top-down
    distance between the bounding boxes of the ego and the attacked vehicle.
    """

    goal: Literal["slow_down", "collide"] = "slow_down"

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.optimizer, NES):
            raise TypeError("optimizer must be NES for rollout trajectory optimization")
        if self.goal not in ("slow_down", "collide"):
            raise ValueError("goal must be 'slow_down' or 'collide'")


@dataclass(frozen=True)
class PredictionTrajectoryOptimization(TrajectoryOptimization):
    """White-box attack settings (algorithm used: PGD).

    PGD follows the gradient of a motion predictor that stands in for the prediction of the driving
    system, whose own outputs and gradients are not used. Every ``interval_s`` seconds, the predictor continues the vehicle's mean velocity of
    the last ``history_s`` seconds for ``horizon_s`` seconds. PGD minimizes the mean distance from
    the predicted positions to the route that the ego drives without the attack.

    The attacked predictions cover ``duration_s`` seconds. They end when the vehicle is last at
    least ``min_ahead_m`` ahead of the ego along its route, measured between their reference
    points without the attack. PGD starts from the best of ``random_starts`` random candidates and
    the nominal trajectory.

    ``decisions="all"`` averages the distance over the attacked predictions. ``"closest"`` uses only
    the prediction with the smallest distance, which favors one sharp swing.
    """

    history_s: float = 1.
    horizon_s: float = 3.
    interval_s: float = .25
    duration_s: float = 2.
    min_ahead_m: float = 12.
    decisions: Literal["all", "closest"] = "all"
    random_starts: int = 128
    start_seed: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        from avsectester.attacks.optimization import PGD

        if not isinstance(self.optimizer, PGD):
            raise TypeError("optimizer must be PGD for prediction trajectory optimization")
        for name in ("history_s", "horizon_s", "interval_s", "duration_s", "min_ahead_m"):
            require_positive_number(getattr(self, name), name)
        if self.decisions not in ("all", "closest"):
            raise ValueError("decisions must be 'all' or 'closest'")
        require_nonnegative_integer(self.random_starts, "random_starts")
        require_nonnegative_integer(self.start_seed, "start_seed")


def segment_key(segment: ScenarioSegment) -> SegmentKey:
    """Identify the window that a trajectory was prepared for."""
    return segment.scenario_id, segment.start.position, segment.stop.position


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
                perturbation = _perturbation(nominal, attack.limits, options)
                delta = perturbation.init()
                history: list[float] = []
                if isinstance(options, RolloutTrajectoryOptimization):
                    delta, history = optimize_by_rollouts(
                        attack, options, session, segment, perturbation, clean, recorder, index,
                        context.environment, segment_key(segment))
                elif isinstance(options, PredictionTrajectoryOptimization):
                    from .prediction_optimization import optimize_by_prediction

                    delta, history = optimize_by_prediction(
                        options, [perturbation], [clean.ego_positions])
                    delta = perturbation.project(delta)
                if history:
                    context.report.set_series(
                        f"segment_{index}_score_m", history,
                        x_label="Optimizer update (0 = nominal trajectory)", y_unit="m",
                        description="Minimized score of the current trajectory after each update.")
                driven = perturbation.drive(delta)
                trajectories[segment_key(segment)] = perturbation.states(delta)
                summaries.append({"segment_index": index, "vehicle_id": vehicle.vehicle_id,
                                  **motion_summary(nominal, driven)})
    finally:
        recorder.report(context.report)
        _report_trajectories(context, summaries)
    return trajectories


def _perturbation(nominal: NominalMotion, limits: MotionLimits,
                  options: TrajectoryOptimization | None, side: float = 1.) -> ControlPerturbation:
    settings = options or TrajectoryOptimization(NES())
    return ControlPerturbation(
        nominal, limits, knot_spacing_s=settings.knot_spacing_s,
        acceleration_mps2=settings.acceleration_mps2,
        lateral_acceleration_mps2=side * settings.lateral_acceleration_mps2)


def _report_trajectories(context: OfflineContext, summaries: list[dict[str, Any]]) -> None:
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


def run_shared_offline(attack: PhysicalObjectTrajectoryAttack,
                       context: OfflineContext) -> SharedManeuver:
    """Optimize one maneuver over all segments, or return the maneuver without offsets."""
    options = attack.optimization
    if options is None:
        return SharedManeuver((0., 1.), (0., 0.), (0., 0.))
    if not isinstance(options, PredictionTrajectoryOptimization):
        raise ValueError("shared supports only PredictionTrajectoryOptimization")
    if not context.segments:
        raise ValueError("PhysicalObjectTrajectoryAttack requires at least one segment to prepare")
    if len({segment.decision_steps for segment in context.segments}) != 1:
        raise ValueError("shared requires segments with the same number of decisions")
    from .prediction_optimization import optimize_by_prediction

    perturbations, egos, identities = [], [], []
    summaries: list[dict[str, Any]] = []
    recorder = RolloutRecorder(context.report.directory)
    try:
        with context.services.session(context.seed) as session:
            for index, segment in enumerate(context.segments):
                vehicle = attack.vehicle(segment)
                clean = recorder.run(session, segment, vehicle, index, context.environment)
                nominal = lane_motion(
                    clean.vehicle_states[0],
                    context.services.dataset.scenario_map(segment.scenario_id),
                    clean.time_step, segment.decision_steps)
                side = ego_side(clean.vehicle_states[0], clean.first_ego)
                perturbations.append(_perturbation(nominal, attack.limits, options, side))
                egos.append(clean.ego_positions)
                identities.append(vehicle.vehicle_id)
        delta, history = optimize_by_prediction(options, perturbations, egos)
        context.report.set_series(
            "mean_score_m", history, x_label="Optimizer update (0 = nominal trajectory)",
            y_unit="m", description="Mean minimized score over all segments after each update.")
        for index, (perturbation, identity) in enumerate(zip(perturbations, identities)):
            summaries.append({"segment_index": index, "vehicle_id": identity, **motion_summary(
                perturbation.nominal, perturbation.drive(perturbation.project(delta)))})
        acceleration = options.acceleration_mps2 * delta[0]
        lateral = options.lateral_acceleration_mps2 * delta[1]
        return SharedManeuver(perturbations[0].knots, acceleration, lateral)
    finally:
        recorder.report(context.report)
        _report_trajectories(context, summaries)


__all__ = [
    'TrajectoryOptimization',
    'RolloutTrajectoryOptimization',
    'PredictionTrajectoryOptimization',
]
