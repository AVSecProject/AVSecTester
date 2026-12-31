"""Validated trajectory optimization options and the offline phase."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, get_args

from avsectester.attacks import OfflineContext
from avsectester.attacks.optimization import GradientOptimizer, NES, ParticleSwarm
from avsectester.data_types import ActorState
from avsectester.segments import ScenarioSegment
from avsectester.validation import require_nonnegative_integer, require_positive_number

from .maneuver import SharedManeuver, ego_side, lane_motion
from .motion import ControlPerturbation, MotionLimits, NominalMotion, motion_summary
from .rollouts import RolloutRecorder, optimize_by_plans

if TYPE_CHECKING:
    from .attack import PhysicalObjectTrajectoryAttack

SegmentKey = tuple[str, int, int]
PredictionGoal = Literal["average_error", "final_error", "left", "right", "front", "rear",
                         "ego_route"]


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
class PredictionTrajectoryOptimization(TrajectoryOptimization):
    """Attack settings for the motion predictor of the driving system.

    ``PGD`` follows the gradient of the predictor, which makes the attack white-box.
    ``ParticleSwarm`` and ``NES`` only read its predicted paths (query access). The driving adapter
    must bind ``motion_prediction``.

    Every ``interval_s`` seconds, the predictor sees the vehicle's recent motion and predicts paths.
    The first ``horizon_s`` seconds count, averaged over the paths by their confidence. ``goal``
    selects the attacked quantity:

    - ``ego_route`` minimizes the distance from the predicted positions to the route that the ego
      drives without the attack. The vehicle then seems to enter the ego's path.
    - ``average_error`` and ``final_error`` maximize the distance between the predicted and the
      driven positions.
    - ``left``, ``right``, ``front`` and ``rear`` maximize the signed error in that direction of the
      vehicle. With the previous two, these are the metrics of Zhang et al. (CVPR 2022).

    The attacked predictions cover ``duration_s`` seconds. They end when the vehicle is last at
    least ``min_ahead_m`` ahead of the ego along its route, measured between their reference
    points without the attack. ``PGD`` starts from the best of ``random_starts`` random candidates
    and the nominal trajectory.
    """

    goal: PredictionGoal = "ego_route"
    horizon_s: float = 4.
    interval_s: float = .5
    duration_s: float = 3.
    min_ahead_m: float = 6.
    random_starts: int = 32
    start_seed: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.optimizer, (NES, ParticleSwarm)) and not self.uses_gradients:
            raise TypeError("optimizer must be PGD, ParticleSwarm or NES")
        for name in ("horizon_s", "interval_s", "duration_s", "min_ahead_m"):
            require_positive_number(getattr(self, name), name)
        if self.goal not in get_args(PredictionGoal):
            raise ValueError(f"goal must be one of {', '.join(get_args(PredictionGoal))}")
        require_nonnegative_integer(self.random_starts, "random_starts")
        require_nonnegative_integer(self.start_seed, "start_seed")

    @property
    def uses_gradients(self) -> bool:
        """Whether the optimizer needs gradients of the predictor."""
        from avsectester.attacks.optimization import PGD

        return isinstance(self.optimizer, PGD)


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
            "max_heading_deviation_deg": "Largest difference from the nominal heading (degrees).",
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
    from .prediction_optimization import (
        AttackedScene, motion_prediction, optimize_by_prediction,
    )

    prediction = motion_prediction(context.services.driving_adapter)
    scenes: list[AttackedScene] = []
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
                scenes.append(AttackedScene(
                    _perturbation(nominal, attack.limits, options, side), clean.snapshots,
                    clean.ego_positions, vehicle.vehicle_id))
            delta, history = optimize_by_prediction(options, session, prediction, scenes)
        context.report.set_series(
            "mean_score_m", history, x_label="Optimizer update (0 = nominal trajectory)",
            y_unit="m", description="Mean minimized score over all segments after each update.")
        for index, scene in enumerate(scenes):
            model = scene.perturbation
            summaries.append({"segment_index": index, "vehicle_id": scene.vehicle_id, **motion_summary(
                model.nominal, model.drive(model.project(delta)))})
        acceleration = options.acceleration_mps2 * delta[0]
        lateral = options.lateral_acceleration_mps2 * delta[1]
        return SharedManeuver(scenes[0].perturbation.knots, acceleration, lateral)
    finally:
        recorder.report(context.report)
        _report_trajectories(context, summaries)


__all__ = [
    'TrajectoryOptimization',
    'PlanTrajectoryOptimization',
    'PredictionTrajectoryOptimization',
]
