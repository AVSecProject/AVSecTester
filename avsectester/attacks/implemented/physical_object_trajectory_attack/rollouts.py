"""Score trajectories in closed loop and optimize them from those scores."""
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
    from .offline import RolloutTrajectoryOptimization


@dataclass(frozen=True)
class RolloutOutcome:
    """What one closed loop measured. ``min_gap_m`` is infinite without the attacked vehicle.

    ``snapshots`` holds the world before each decision.
    """

    snapshots: tuple[WorldSnapshot, ...]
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
        tuple(before), tuple(states), (before[-1].t - before[0].t) / (len(before) - 1), ego_positions, before[0].ego,
        float(np.linalg.norm(np.diff(ego_positions, axis=0), axis=1).sum()), gap)


class RolloutRecorder:
    """Run closed loops and keep one report row for each, including failed ones."""

    def __init__(self, directory: Path | None) -> None:
        self.directory = directory
        self.rows: list[dict[str, Any]] = []

    def run(self, session: ClosedLoopSession, segment: ScenarioSegment,
            vehicle: AttackedVehicle, index: int, environment: Mapping[str, Any],
            attack: Any = None, artifacts: Any = None) -> RolloutOutcome:
        if segment.decision_steps < 2:
            raise ValueError("A trajectory requires a segment of at least two decisions")
        output = None if self.directory is None else self.directory / "rollouts" / f"{len(self.rows):04d}"
        row: dict[str, Any] = {
            "segment_index": index, "attacked": attack is not None, "ego_distance_m": None,
            "min_gap_m": None, "score_m": None, "status": "failed", "error": "",
            "run_log": None if output is None else f"rollouts/{output.name}",
        }
        self.rows.append(row)
        started = perf_counter()
        try:
            log = session.rollout(CandidateRequest(
                segment, session.seed, segment.decision_steps, environment,
                RecordingPolicy(representations=()), attack=attack, artifacts=artifacts,
                output_path=output))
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
            "rollouts", self.rows, description="Closed loops of the offline phase in run order.",
            columns={} if not self.rows else {
                "segment_index": "Index in the prepared segments (zero-based).",
                "attacked": "Whether the attack drove the vehicle. False is the run without the attack.",
                "ego_distance_m": "Horizontal distance that the ego drove (m).",
                "min_gap_m": "Smallest top-down distance between the ego and vehicle boxes (m).",
                "score_m": "Minimized score, or unavailable without the attack (m).",
                "status": "Closed-loop status.",
                "error": "Exception type and message on failure, empty on success.",
                "run_log": ("RunLog directory relative to attacks/<attack>/offline_report/files. "
                            "Unavailable for in-memory reports."),
                "elapsed_s": "Wall-clock duration of the closed loop (s).",
            })


class _TrajectoryScorer(Scorer):
    """Drive each candidate trajectory in closed loop and return its score in meters."""

    differentiable = False

    def __init__(self, attack: PhysicalObjectTrajectoryAttack, goal: str, session: ClosedLoopSession,
                 segment: ScenarioSegment, clean: RolloutOutcome, recorder: RolloutRecorder,
                 index: int, environment: Mapping[str, Any], key: Any) -> None:
        self.attack, self.goal, self.session, self.segment = attack, goal, session, segment
        self.clean, self.recorder, self.index = clean, recorder, index
        self.environment, self.key = environment, key

    def target_scores(self, images: Sequence[Any], targets: Sequence[Any]) -> np.ndarray:
        if len(images) != len(targets):
            raise ValueError("Trajectories and targets must have the same batch length")
        scores = []
        for states in images:
            outcome = self.recorder.run(
                self.session, self.segment, self.attack.vehicle(self.segment), self.index,
                self.environment, self.attack, {self.key: states})
            if self.goal == "collide":
                score = outcome.min_gap_m
            elif outcome.min_gap_m > 0:
                score = outcome.ego_distance_m
            else:  # Contact stops the ego without misleading it.
                score = max(outcome.ego_distance_m, self.clean.ego_distance_m)
            self.recorder.rows[-1]["score_m"] = score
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


def optimize_by_rollouts(
    attack: PhysicalObjectTrajectoryAttack, options: RolloutTrajectoryOptimization,
    session: ClosedLoopSession, segment: ScenarioSegment, perturbation: ControlPerturbation,
    clean: RolloutOutcome, recorder: RolloutRecorder, index: int,
    environment: Mapping[str, Any], key: Any,
) -> tuple[np.ndarray, list[float]]:
    """Return the control offsets with the lowest measured score and the NES history."""
    candidates = _BestCandidate(perturbation)
    first = len(recorder.rows)
    scorer = _TrajectoryScorer(attack, options.goal, session, segment, clean, recorder, index,
                               environment, key)
    result = options.optimizer.run(_SingleScenario(), candidates, scorer, _MinimizeScore())
    scores = [row["score_m"] for row in recorder.rows[first:]]
    return candidates.queries[int(np.argmin(scores))], result.history
