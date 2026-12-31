"""Record closed loops and optimize a trajectory from the plans of the driving system."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np

from avsectester.attacks.offline_report import OfflineReport
from avsectester.attacks.optimization import (
    AdversarialSample, DataSource, OptimizationObjective, Scorer,
)
from avsectester.data_types import ActorState, WorldSnapshot
from avsectester.execution.runner import RecordingPolicy
from avsectester.execution.services import CandidateRequest, ClosedLoopSession
from avsectester.geometry.boxes import oriented_boxes_distance
from avsectester.runlog import StepRecord
from avsectester.segments import ScenarioSegment

from .motion import ControlPerturbation
from .vehicle import AttackedVehicle

if TYPE_CHECKING:
    from .attack import PhysicalObjectTrajectoryAttack
    from .offline import PlanTrajectoryOptimization


@dataclass(frozen=True)
class RolloutOutcome:
    """What one closed loop measured. ``min_gap_m`` is infinite without the attacked vehicle.

    ``snapshots`` holds the world before each decision and ``plans`` the planned waypoints.
    """

    snapshots: tuple[WorldSnapshot, ...]
    plans: tuple[Any, ...]
    vehicle_states: tuple[ActorState, ...]
    time_step: float
    ego_positions: np.ndarray
    first_ego: ActorState
    ego_distance_m: float
    min_gap_m: float


def _outcome(steps: Sequence[StepRecord], vehicle: AttackedVehicle, attacked: bool) -> RolloutOutcome:
    before = [step.physical_pre for step in steps]
    states: list[ActorState] = []
    gap = math.inf
    if attacked or vehicle.in_scenario:
        for snapshot in before:
            state, ego = vehicle.state(snapshot), snapshot.ego
            if state is None:
                raise ValueError(f"Vehicle {vehicle.vehicle_id!r} must be present in the whole segment")
            if ego.extent is None or state.extent is None:
                raise ValueError(f"Scoring requires the box extents of the ego and "
                                 f"{vehicle.vehicle_id!r}")
            states.append(state)
            gap = min(gap, float(oriented_boxes_distance(
                ego.box_transform(), ego.extent, state.box_transform(), state.extent)))
    ego_positions = np.stack([np.asarray(state.ego.pose)[:2, 3]
                              for state in (*before, steps[-1].physical_post)])
    return RolloutOutcome(
        tuple(before), tuple(getattr(step.produced_command, "trajectory", None) for step in steps),
        tuple(states), (before[-1].t - before[0].t) / (len(before) - 1), ego_positions, before[0].ego,
        float(np.linalg.norm(np.diff(ego_positions, axis=0), axis=1).sum()), gap)


def planned_distance(plan: Any, horizon_s: float) -> float:
    """Return the length of a plan's first ``horizon_s`` seconds in meters."""
    if plan is None or len(plan) < 2:
        raise ValueError("PlanTrajectoryOptimization requires a driving system that plans a trajectory")
    times = np.array([time_us for _, _, time_us in plan], dtype=float) / 1e6
    positions = np.array([position for position, _, _ in plan], dtype=float)[:, :2]
    if times[-1] - times[0] < horizon_s - 1e-3:
        raise ValueError(f"The driving system plans less than horizon_s={horizon_s:g} s ahead")
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))]
    return float(np.interp(times[0] + horizon_s, times, lengths))


class RolloutRecorder:
    """Run rollouts and keep one report row for each, including failed ones."""

    def __init__(self, directory: Path | None) -> None:
        self.directory = directory
        self.rows: list[dict[str, Any]] = []

    def run(self, session: ClosedLoopSession, segment: ScenarioSegment,
            vehicle: AttackedVehicle, index: int, environment: Mapping[str, Any],
            attack: Any = None, artifacts: Any = None, *,
            open_loop: bool = False) -> RolloutOutcome:
        """Run one segment. With ``open_loop``, the ego follows its recorded motion."""
        if segment.decision_steps < 2:
            raise ValueError("A trajectory requires a segment of at least two decisions")
        output = None if self.directory is None else self.directory / "rollouts" / f"{len(self.rows):04d}"
        row: dict[str, Any] = {
            "segment_index": index, "attacked": attack is not None, "open_loop": open_loop,
            "ego_distance_m": None,
            "min_gap_m": None, "score_m": None, "status": "failed", "error": "",
            "run_log": None if output is None else f"rollouts/{output.name}",
        }
        self.rows.append(row)
        started = perf_counter()
        try:
            log = session.rollout(CandidateRequest(
                segment, session.seed, segment.decision_steps, environment,
                RecordingPolicy(representations=()), attack=attack, artifacts=artifacts,
                output_path=output, open_loop=open_loop))
            if log.status != "completed" or len(log.steps) != segment.decision_steps:
                raise ValueError("Scoring requires every decision of the segment")
            outcome = _outcome(log.steps, vehicle, attack is not None)
            row.update(status="completed", ego_distance_m=outcome.ego_distance_m,
                       min_gap_m=outcome.min_gap_m if math.isfinite(outcome.min_gap_m) else None)
            return outcome
        except BaseException as error:
            row["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            row["elapsed_s"] = perf_counter() - started

    def report(self, report: OfflineReport) -> None:
        """Write the rows collected so far."""
        report.set_table(
            "rollouts", self.rows, description="Rollouts of the offline phase in run order.",
            columns={} if not self.rows else {
                "segment_index": "Index in the prepared segments (zero-based).",
                "attacked": "Whether the attack drove the vehicle. False is the run without the attack.",
                "open_loop": "Whether the ego followed its recorded motion instead of the driving system.",
                "ego_distance_m": "Horizontal distance that the ego drove (m).",
                "min_gap_m": "Smallest top-down distance between the ego and vehicle boxes (m).",
                "score_m": "Mean planned distance of the ego, or unavailable without a plan score (m).",
                "status": "Rollout status.",
                "error": "Exception type and message on failure, empty on success.",
                "run_log": ("RunLog directory relative to attacks/<attack>/offline_report/files. "
                            "Unavailable for in-memory reports."),
                "elapsed_s": "Wall-clock duration of the rollout (s).",
            })


class _PlanScorer(Scorer):
    """Show each candidate trajectory to the driving system and return its planned distance."""

    differentiable = False

    def __init__(self, attack: PhysicalObjectTrajectoryAttack, horizon_s: float,
                 session: ClosedLoopSession, segment: ScenarioSegment, recorder: RolloutRecorder,
                 index: int, environment: Mapping[str, Any], key: Any) -> None:
        self.attack, self.horizon_s, self.session, self.segment = attack, horizon_s, session, segment
        self.recorder, self.index, self.environment, self.key = recorder, index, environment, key
        self.clean = self._planned_distance()[0]

    def _planned_distance(self, attack: Any = None, artifacts: Any = None) -> tuple[float, float]:
        outcome = self.recorder.run(
            self.session, self.segment, self.attack.vehicle(self.segment), self.index,
            self.environment, attack, artifacts, open_loop=True)
        score = float(np.mean([planned_distance(plan, self.horizon_s) for plan in outcome.plans]))
        self.recorder.rows[-1]["score_m"] = score
        return score, outcome.min_gap_m

    def target_scores(self, images: Sequence[Any], targets: Sequence[Any]) -> np.ndarray:
        if len(images) != len(targets):
            raise ValueError("Trajectories and targets must have the same batch length")
        scores = []
        for states in images:
            score, gap = self._planned_distance(self.attack, {self.key: states})
            if gap <= 0:  # Braking for a car that already touches the ego is no gain.
                score = self.recorder.rows[-1]["score_m"] = max(score, self.clean)
            scores.append(score)
        return np.asarray(scores, dtype=float)


class _MinimizeScore(OptimizationObjective):
    def loss(self, score: Any) -> Any:
        return score


class _SingleScenario(DataSource):
    """The perturbation holds the nominal motion, so the sample carries no data."""

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> AdversarialSample:
        if index != 0:
            raise IndexError(index)
        return AdversarialSample(None, None)


class _BestCandidate(ControlPerturbation):
    """Remember the variables in query order, so the best measured one can be deployed."""

    def __init__(self, base: ControlPerturbation) -> None:
        self.__dict__.update(base.__dict__)
        self.queries: list[np.ndarray] = []

    def apply(self, sample: AdversarialSample, delta: np.ndarray) -> tuple[ActorState, ...]:
        self.queries.append(np.array(delta))
        return super().apply(sample, delta)


def optimize_by_plans(
    attack: PhysicalObjectTrajectoryAttack, options: PlanTrajectoryOptimization,
    session: ClosedLoopSession, segment: ScenarioSegment, perturbation: ControlPerturbation,
    recorder: RolloutRecorder, index: int, environment: Mapping[str, Any], key: Any,
) -> tuple[np.ndarray, list[float]]:
    """Return the control offsets with the lowest measured score and the optimizer's history."""
    candidates = _BestCandidate(perturbation)
    scorer = _PlanScorer(attack, options.horizon_s, session, segment, recorder, index, environment, key)
    first = len(recorder.rows)
    result = options.optimizer.run(_SingleScenario(), candidates, scorer, _MinimizeScore())
    scores = [row["score_m"] for row in recorder.rows[first:]]
    return candidates.queries[int(np.argmin(scores))], result.history
