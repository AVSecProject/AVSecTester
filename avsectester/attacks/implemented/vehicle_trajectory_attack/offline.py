"""Validated trajectory optimization options and the offline phase."""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np

from avsectester.attacks import OfflineContext
from avsectester.attacks.optimization import GradientOptimizer, NES, ParticleSwarm
from avsectester.data_types import ActorState
from avsectester.segments import ScenarioSegment
from avsectester.validation import require_nonnegative_integer, require_positive_number

from .maneuver import SharedManeuver, ego_side, lane_motion
from .motion import ControlPerturbation, MotionLimits, NominalMotion, motion_summary
from .rollouts import RolloutRecorder, optimize_by_plans

if TYPE_CHECKING:
    from .attack import VehicleTrajectoryAttack

SegmentKey = tuple[str, int, int]
PredictionGoal = Literal["average_error", "final_error", "left", "right", "front", "rear",
                         "ego_route", "ego_braking"]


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
class PlanTrajectoryOptimization(TrajectoryOptimization):
    """Black-box attack settings for a driving system that plans a trajectory.

    Every query shows one candidate trajectory of the vehicle to the driving system in the whole
    segment, while the ego follows its recorded motion. The score is the distance that the ego plans
    to drive in the next ``horizon_s`` seconds, averaged over the decisions. A low score means that
    the ego plans to brake. A trajectory that touches the ego counts as no gain.
    """

    horizon_s: float = 4.

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.optimizer, (NES, ParticleSwarm)):
            raise TypeError("optimizer must be ParticleSwarm or NES")
        require_positive_number(self.horizon_s, "horizon_s")


@dataclass(frozen=True)
class BrakingRule:
    """Safe-distance rule that tells how hard the ego must brake for a vehicle in its path.

    The ego has to stop ``stop_margin_m`` before the place where the vehicle would stop if it braked
    with ``vehicle_deceleration_mps2``. The required deceleration counts up to
    ``max_deceleration_mps2``. The vehicle is in the path when it comes within ``lateral_margin_m`` of
    the ego's width. The defaults are the settings of Autoware's stop planner, except for the largest
    deceleration.
    """

    vehicle_deceleration_mps2: float = 1.2
    stop_margin_m: float = 5.
    lateral_margin_m: float = .3
    max_deceleration_mps2: float = 4.

    def __post_init__(self) -> None:
        for item in fields(self):
            require_positive_number(getattr(self, item.name), item.name)


@dataclass(frozen=True)
class PredictionTrajectoryOptimization(TrajectoryOptimization):
    """Attack settings for the motion predictor of the driving system.

    ``PGD`` and ``Adam`` follow the gradient of the predictor, which makes the attack white-box.
    ``ParticleSwarm`` and ``NES`` only read its predicted paths (query access). The driving adapter
    must bind ``motion_prediction``.

    Every ``interval_s`` seconds, the predictor sees the vehicle's recent motion and predicts paths.
    The first ``horizon_s`` seconds count, averaged over the paths by their confidence. ``goal``
    selects the attacked quantity:

    - ``ego_route`` minimizes the distance from the predicted positions to the route that the ego
      drives without the attack. The vehicle then seems to enter the ego's path.
    - ``ego_braking`` maximizes how hard the ego must brake for the most confident path, from the
      position and speed that the ego has at that time without the attack. ``braking`` holds the
      rule. Instead of all predictions, the best consecutive ones over ``sustained_s`` seconds count,
      because planners ignore short alarms. They look only about a second ahead for vehicles
      outside their lane, so choose a short ``horizon_s`` and ``interval_s``. The score is the part of
      ``max_deceleration_mps2`` that is not reached.
    - ``average_error`` and ``final_error`` maximize the distance between the predicted and the
      driven positions.
    - ``left``, ``right``, ``front`` and ``rear`` maximize the signed error in that direction of the
      vehicle. With the previous two, these are the metrics of Zhang et al. (CVPR 2022).

    The attacked predictions cover ``duration_s`` seconds. They end when the vehicle is last at
    least ``min_ahead_m`` ahead of the ego along its route, measured between their reference
    points without the attack. ``PGD`` and ``Adam`` start from the best of ``random_starts`` random
    candidates and the nominal trajectory.

    The vehicle can change its motion during the whole segment. With ``lead_s``, it keeps its nominal
    motion until that many seconds before the first attacked prediction. An ego that notices the
    vehicle earlier can slow down early, which leaves it more room later. ``shared`` and
    ``follow_lane`` maneuvers do not support ``lead_s``.
    """

    goal: PredictionGoal = "ego_route"
    horizon_s: float = 4.
    interval_s: float = .5
    duration_s: float = 3.
    min_ahead_m: float = 6.
    sustained_s: float = .4
    lead_s: float | None = None
    braking: BrakingRule = BrakingRule()
    random_starts: int = 32
    start_seed: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.optimizer, (NES, ParticleSwarm)) and not self.uses_gradients:
            raise TypeError("optimizer must be PGD, Adam, ParticleSwarm or NES")
        for name in ("horizon_s", "interval_s", "duration_s", "min_ahead_m", "sustained_s"):
            require_positive_number(getattr(self, name), name)
        if self.lead_s is not None:
            require_positive_number(self.lead_s, "lead_s")
        if not isinstance(self.braking, BrakingRule):
            raise TypeError("braking must be a BrakingRule")
        if self.goal not in get_args(PredictionGoal):
            raise ValueError(f"goal must be one of {', '.join(get_args(PredictionGoal))}")
        if self.goal == "ego_braking" and self.sustained_s > self.duration_s:
            raise ValueError("sustained_s must not exceed duration_s")
        require_nonnegative_integer(self.random_starts, "random_starts")
        require_nonnegative_integer(self.start_seed, "start_seed")

    @property
    def score_unit(self) -> tuple[str, str]:
        """Suffix and unit of the reported scores."""
        return ("mps2", "m/s^2") if self.goal == "ego_braking" else ("m", "m")

    @property
    def uses_gradients(self) -> bool:
        """Whether the optimizer needs gradients of the predictor."""
        from avsectester.attacks.optimization import Adam, PGD

        return isinstance(self.optimizer, (PGD, Adam))


def segment_key(segment: ScenarioSegment) -> SegmentKey:
    """Identify the window that a trajectory was prepared for."""
    return segment.scenario_id, segment.start.position, segment.stop.position


def run_offline(
    attack: VehicleTrajectoryAttack, context: OfflineContext,
) -> dict[SegmentKey, tuple[ActorState, ...]]:
    """Record the nominal motion of each segment's vehicle, then optionally optimize it."""
    if not context.segments:
        raise ValueError("VehicleTrajectoryAttack requires at least one segment to prepare")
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
                perturbation = _perturbation(
                    nominal, attack.limits, options,
                    start_s=_start_time(options, nominal, clean.ego_positions))
                delta = perturbation.init()
                history: list[float] = []
                if isinstance(options, PlanTrajectoryOptimization):
                    delta, history = optimize_by_plans(
                        attack, options, session, segment, perturbation, recorder, index,
                        context.environment, segment_key(segment))
                elif isinstance(options, PredictionTrajectoryOptimization):
                    from .prediction_optimization import (
                        AttackedScene, motion_prediction, optimize_by_prediction,
                    )

                    delta, history = optimize_by_prediction(
                        options, session, motion_prediction(context.services.driving_adapter),
                        [AttackedScene(perturbation, clean.snapshots, clean.ego_positions,
                                       vehicle.vehicle_id)])
                    delta = perturbation.project(delta)
                if history:
                    suffix, unit = (options.score_unit if isinstance(
                        options, PredictionTrajectoryOptimization) else ("m", "m"))
                    context.report.set_series(
                        f"segment_{index}_score_{suffix}", history,
                        x_label="Optimizer update (0 = nominal trajectory)", y_unit=unit,
                        description="Minimized score of the current trajectory after each update.")
                driven = perturbation.drive(delta)
                trajectories[segment_key(segment)] = perturbation.states(delta)
                summaries.append({"segment_index": index, "vehicle_id": vehicle.vehicle_id,
                                  **motion_summary(nominal, driven)})
    finally:
        recorder.report(context.report)
        _report_trajectories(context, summaries)
    return trajectories


def _start_time(options: TrajectoryOptimization | None, nominal: NominalMotion,
                ego_positions: np.ndarray) -> float:
    """Return when the vehicle may leave its nominal motion, in seconds after the start."""
    if not isinstance(options, PredictionTrajectoryOptimization) or options.lead_s is None:
        return 0.
    from .prediction_optimization import attacked_decisions

    first = attacked_decisions(
        nominal.positions, ego_positions, nominal.time_step, min_ahead_m=options.min_ahead_m,
        duration_s=options.duration_s, interval_s=options.interval_s)[0]
    return max(0., float(first) * nominal.time_step - options.lead_s)


def _perturbation(nominal: NominalMotion, limits: MotionLimits,
                  options: TrajectoryOptimization | None, side: float = 1.,
                  start_s: float = 0.) -> ControlPerturbation:
    settings = options or TrajectoryOptimization(NES())
    return ControlPerturbation(
        nominal, limits, knot_spacing_s=settings.knot_spacing_s,
        acceleration_mps2=settings.acceleration_mps2,
        lateral_acceleration_mps2=side * settings.lateral_acceleration_mps2, start_s=start_s)


def _report_trajectories(context: OfflineContext, summaries: list[dict[str, Any]]) -> None:
    context.report.set_table(
        "trajectories", summaries,
        description="Deployed trajectory of the attacked vehicle in each segment.",
        columns={} if not summaries else {
            "segment_index": "Index in the prepared segments (zero-based).",
            "vehicle_id": "Attacked vehicle.",
            "max_deviation_m": "Largest horizontal distance to the nominal position (m).",
            "max_heading_deviation_deg": "Largest difference from the nominal heading (degrees).",
            "max_acceleration_mps2": "Largest longitudinal acceleration (m/s^2).",
            "max_deceleration_mps2": "Largest longitudinal deceleration (m/s^2).",
            "max_lateral_acceleration_mps2": "Largest lateral acceleration (m/s^2).",
            "peak_longitudinal_jerk_mps3": "Longitudinal jerk averaged over 0.5 s (m/s^3).",
            "peak_lateral_jerk_mps3": "Lateral jerk averaged over 0.5 s (m/s^3).",
        })


def run_lane_offline(
    attack: VehicleTrajectoryAttack, context: OfflineContext,
) -> SharedManeuver | dict[SegmentKey, SharedManeuver]:
    """Optimize maneuvers relative to the vehicle's lane.

    Returns one maneuver over all segments with ``shared``, otherwise one for each segment.
    Without an optimization, the maneuvers have no offsets.
    """
    options = attack.optimization
    if options is None:
        idle = SharedManeuver((0., 1.), (0., 0.), (0., 0.))
        return idle if attack.shared else {segment_key(segment): idle for segment in context.segments}
    if not isinstance(options, PredictionTrajectoryOptimization):
        raise ValueError("shared and follow_lane support only PredictionTrajectoryOptimization")
    if options.lead_s is not None:
        raise ValueError("shared and follow_lane do not support lead_s, because their maneuvers "
                         "start at once")
    if not context.segments:
        raise ValueError("VehicleTrajectoryAttack requires at least one segment to prepare")
    if attack.shared and len({segment.decision_steps for segment in context.segments}) != 1:
        raise ValueError("shared requires segments with the same number of decisions")
    from .prediction_optimization import (
        AttackedScene, motion_prediction, optimize_by_prediction,
    )

    prediction = motion_prediction(context.services.driving_adapter)
    suffix, unit = options.score_unit
    summaries: list[dict[str, Any]] = []
    recorder = RolloutRecorder(context.report.directory)

    def optimize(scenes: list[AttackedScene], name: str, description: str) -> SharedManeuver:
        delta, history = optimize_by_prediction(options, session, prediction, scenes)
        context.report.set_series(
            f"{name}_{suffix}", history, x_label="Optimizer update (0 = nominal trajectory)",
            y_unit=unit, description=description)
        for scene in scenes:
            model = scene.perturbation
            summaries.append({
                "segment_index": len(summaries), "vehicle_id": scene.vehicle_id,
                **motion_summary(model.nominal, model.drive(model.project(delta)))})
        return SharedManeuver(scenes[0].perturbation.knots, options.acceleration_mps2 * delta[0],
                              options.lateral_acceleration_mps2 * delta[1])

    try:
        with context.services.session(context.seed) as session:
            scenes: list[AttackedScene] = []
            maneuvers: dict[SegmentKey, SharedManeuver] = {}
            for index, segment in enumerate(context.segments):
                vehicle = attack.vehicle(segment)
                clean = recorder.run(session, segment, vehicle, index, context.environment)
                nominal = lane_motion(
                    clean.vehicle_states[0],
                    context.services.dataset.scenario_map(segment.scenario_id),
                    clean.time_step, segment.decision_steps)
                side = ego_side(clean.vehicle_states[0], clean.first_ego)
                scene = AttackedScene(
                    _perturbation(nominal, attack.limits, options, side), clean.snapshots,
                    clean.ego_positions, vehicle.vehicle_id)
                if attack.shared:
                    scenes.append(scene)
                else:
                    maneuvers[segment_key(segment)] = optimize(
                        [scene], f"segment_{index}_score",
                        "Minimized score of the current maneuver after each update.")
            if attack.shared:
                return optimize(scenes, "mean_score",
                                "Mean minimized score over all segments after each update.")
            return maneuvers
    finally:
        recorder.report(context.report)
        _report_trajectories(context, summaries)


__all__ = [
    'TrajectoryOptimization',
    'PlanTrajectoryOptimization',
    'BrakingRule',
    'PredictionTrajectoryOptimization',
]
