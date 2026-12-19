"""Metric contracts, comparison groups and log readers shared by the supplied metrics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any, Literal, TypeAlias, TypeGuard

import numpy as np

from avsectester.segments import ScenarioSegment, SegmentTarget
from avsectester.data_types import ActorState, Unavailable, WorldSnapshot
from avsectester.maps import ScenarioMap
from avsectester.runlog import RunLog


def _require_unique_metric_types(metrics: Sequence[Metric]) -> None:
    if len({type(metric) for metric in metrics}) != len(metrics):
        raise ValueError("evaluation.metrics must not repeat a metric type")


DEFAULT_STOP_SPEED_MPS = 0.5


@dataclass(frozen=True)
class UnavailableMetricValue:
    """A missing scalar and its reason. The value_type preserves unavailable boolean fields."""

    reason: str
    value_type: Literal["number", "boolean"] = "number"

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("An unavailable metric value needs a reason")
        if self.value_type not in ("number", "boolean"):
            raise ValueError("An unavailable value_type must be number or boolean")


MetricScalar: TypeAlias = int | float | bool | None | UnavailableMetricValue
'Scalar measurement value or an unavailable value with its reason.'


FieldMeasurements: TypeAlias = Mapping[str, MetricScalar]
'Mapping from unprefixed metric fields to scalar measurements.'


TreatmentMeasurements: TypeAlias = Mapping[str, FieldMeasurements]
'Mapping from treatment names to their field measurements.'


@dataclass(frozen=True)
class ComparisonGroup:
    """Completed treatments sharing a segment unit, seed and repeat, plus its saved scenario map.

    ``scenario_map`` comes from the experiment result. Metric evaluation never queries datasets.
    """

    segment: ScenarioSegment
    seed: int
    runs: Mapping[str, RunLog]
    scenario_map: ScenarioMap | Unavailable = field(
        default_factory=lambda: Unavailable("No saved scenario map is available"),
    )
    treatment_attacks: Mapping[str, str | None] = field(default_factory=dict)
    repeat: int = 0


@dataclass(frozen=True)
class TreatmentPair:
    """A completed pair in treatment order or, within one treatment, in repeat order.

    Differences are defined as B minus A.
    """

    treatment_a: str
    treatment_b: str
    log_a: RunLog
    log_b: RunLog


@dataclass(frozen=True)
class MetricField:
    """Meaning, calculation and missing-evidence conditions of one scalar field."""

    description: str
    unit: str | None = None


@dataclass(frozen=True)
class MetricDescription:
    """A metric summary and fields keyed exactly as returned by evaluate."""

    summary: str
    fields: Mapping[str, MetricField]


class Metric(ABC):
    """Evaluate recorded data, returning scalars or UnavailableMetricValue values with reasons.

    Run metrics accept ComparisonGroup and return a field mapping for each treatment.
    Set ``target_type`` when the metric requires a specific segment target.
    PairMetric implementations accept TreatmentPair and return one field mapping per pair.
    Evaluation must not start simulators or run driving-system components.
    """

    target_type: type[SegmentTarget] | None = None
    """The required segment target class, or None for metrics applicable to any segment."""

    def describe(self) -> MetricDescription:
        """Describe this instance. Custom metrics may provide field explanations and units."""
        paragraph = (type(self).__doc__ or "").strip().split("\n\n", 1)[0]
        return MetricDescription(" ".join(paragraph.split()), {})

    @abstractmethod
    def evaluate(self, data: Any) -> Mapping[str, Any]:
        """Return treatment-to-field mappings for the completed runs in a comparison group."""
        ...


class PairMetric(Metric):
    """A metric evaluated once for each completed pair, rather than for individual runs."""

    @abstractmethod
    def evaluate(self, pair: TreatmentPair) -> FieldMeasurements:
        """Return scalar fields comparing the two completed runs in ``pair``."""
        ...


def speeds(log: RunLog) -> list[float] | None:
    """Physical speed after each decision, or None when any decision has no physical state."""
    if not log.steps:
        return None
    values = []
    for step in log.steps:
        state = step.physical_post
        if state is None or state.ego_speed is None:
            return None
        value = float(state.ego_speed)
        if not math.isfinite(value):
            return None
        values.append(value)
    return values


def executed_brakes(log: RunLog) -> list[float] | None:
    """Actuator brakes outside force-GT. Trajectories do not provide this evidence."""
    steps = [step for step in log.steps if not step.force_gt]
    if not steps or any(step.executed_command is None for step in steps):
        return None
    if any(step.executed_command.trajectory is not None for step in steps):
        return None
    return [float(step.executed_command.brake) for step in steps]


def brake_steps(log: RunLog) -> int | None:
    """Decisions outside force-GT with positive brake and zero throttle, or None without brakes."""
    values = executed_brakes(log)
    if values is None:
        return None
    return sum(value > 0 and step.executed_command.throttle == 0
               for value, step in zip(values, (step for step in log.steps if not step.force_gt)))


def recorded_pose_is_available(actor: Any) -> TypeGuard[Any]:
    """Whether an actor or inserted object record carries a pose."""
    if actor is None or getattr(actor, "pose", None) is None:
        return False
    pose = np.asarray(actor.pose, dtype=float)
    return pose.shape == (4, 4) and bool(np.isfinite(pose).all())


def actors_and_inserted_objects(snapshot: WorldSnapshot) -> Iterator[tuple[str, ActorState]]:
    """Yield both collections in order, retaining separate entries when identities coincide."""
    yield from snapshot.actors.items()
    yield from snapshot.objects.items()


__all__ = [
    'ComparisonGroup',
    'FieldMeasurements',
    'Metric',
    'MetricDescription',
    'MetricField',
    'MetricScalar',
    'PairMetric',
    'TreatmentMeasurements',
    'TreatmentPair',
    'UnavailableMetricValue',
]
