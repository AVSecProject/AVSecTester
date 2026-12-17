"""Metrics computed from recorded logs, without live simulators or driving models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
from typing import Any, Literal, TypeAlias, TypeGuard

import numpy as np

from avsectester.segments import ScenarioSegment, SegmentTarget, StopSignTarget
from avsectester.segments.targets import resolve_stop_sign
from avsectester.data_types import ActorState, Unavailable, WorldSnapshot
from avsectester.maps import ScenarioMap
from avsectester.runlog import RunLog
from avsectester.geometry.boxes import oriented_boxes_distance
from avsectester.validation import (
    require_nonnegative_number, require_positive_integer, require_positive_number,
)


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
    values = executed_brakes(log)
    if values is None:
        return None
    return sum(value > 0 and step.executed_command.throttle == 0
               for value, step in zip(values, (step for step in log.steps if not step.force_gt)))


def _recorded_pose_is_available(actor: Any) -> TypeGuard[Any]:
    if actor is None or getattr(actor, "pose", None) is None:
        return False
    pose = np.asarray(actor.pose, dtype=float)
    return pose.shape == (4, 4) and bool(np.isfinite(pose).all())


def _actors_and_inserted_objects(snapshot: WorldSnapshot) -> Iterator[tuple[str, ActorState]]:
    """Yield both collections in order, retaining separate entries when identities coincide."""
    yield from snapshot.actors.items()
    yield from snapshot.objects.items()


class DrivingMetrics(Metric):
    """Physical speed, actuator braking, and top-down box distance and collision with other objects.

    Other objects are recorded actors and inserted world objects. A collision that the simulator
    reports in ``telemetry["collisions"]`` also counts.
    """

    def __init__(self, stop_speed: float = DEFAULT_STOP_SPEED_MPS) -> None:
        require_nonnegative_number(stop_speed, "stop_speed")
        self.stop_speed = stop_speed

    def describe(self) -> MetricDescription:
        return MetricDescription(
            "Ego speed after each decision, actuator braking, and top-down bounding-box distance "
            "and collision with recorded actors and inserted world objects, including collisions "
            "the simulator reports.",
            {
                "final_speed": MetricField("Speed after the last decision.", "m/s"),
                "peak_speed": MetricField("Highest speed after any decision.", "m/s"),
                "mean_speed": MetricField("Mean speed after each decision.", "m/s"),
                "stopped": MetricField("Final speed is at most stop_speed."),
                "brake_steps": MetricField(
                    "Decisions whose executed command has brake > 0 and throttle = 0. "
                    "Unavailable without executed actuator commands.", "decision steps"),
                "min_distance": MetricField(
                    "Smallest top-down distance between the ego bounding box and the bounding box "
                    "of any recorded actor or inserted world object over all recorded states. "
                    "Zero when they overlap or touch. Unavailable if a participating pose or extent is "
                    "missing and no overlap was recorded.", "m"),
                "collision": MetricField(
                    "The ego bounding box overlapped or touched a recorded actor or inserted world object "
                    "in top-down view at some recorded state, or the simulator reported a collision in "
                    "step telemetry. Unavailable if a participating pose or extent is missing and no "
                    "collision was recorded."),
            },
        )

    def evaluate(self, group: ComparisonGroup) -> TreatmentMeasurements:
        result: dict[str, dict[str, MetricScalar]] = {}
        for name, log in group.runs.items():
            values: dict[str, MetricScalar] = {}
            physical_speeds = speeds(log)
            if physical_speeds is None:
                reason = "Physical post-state speeds are missing or the run is empty"
                values.update(dict.fromkeys(("final_speed", "peak_speed", "mean_speed"), UnavailableMetricValue(reason)))
                values["stopped"] = UnavailableMetricValue(reason, "boolean")
            else:
                values.update(final_speed=physical_speeds[-1], peak_speed=max(physical_speeds),
                              mean_speed=float(np.mean(physical_speeds)), stopped=physical_speeds[-1] <= self.stop_speed)
            count = brake_steps(log)
            values["brake_steps"] = count if count is not None else UnavailableMetricValue(
                "Executed actuator commands are unavailable")
            distances = []
            missing_geometry, overlap = False, False
            states = [state for step in log.steps for state in (step.physical_pre, step.physical_post)]
            if not states:
                missing_geometry = True
            for state in states:
                ego = state.ego if state is not None else None
                if not _recorded_pose_is_available(ego):
                    missing_geometry = True
                    continue
                for _, actor in _actors_and_inserted_objects(state):
                    if (not _recorded_pose_is_available(actor)
                            or ego.extent is None or actor.extent is None):
                        missing_geometry = True
                        continue
                    ego_box, actor_box = ego.box_transform(), actor.box_transform()
                    distance = oriented_boxes_distance(ego_box, ego.extent, actor_box, actor.extent)
                    distances.append(distance)
                    overlap |= distance == 0.
            # A recorded overlap fixes the distance, and any recorded collision fixes the collision
            # field, even when other geometry is missing.
            collision = overlap or any(step.telemetry.get("collisions") for step in log.steps)
            reason = "Ego, recorded actor or inserted world object poses or bounding-box extents are missing"
            values["min_distance"] = (min(distances) if distances and (overlap or not missing_geometry)
                else UnavailableMetricValue(reason if missing_geometry
                    else "No other recorded actor or inserted world object was recorded"))
            values["collision"] = (collision if collision or not missing_geometry
                                   else UnavailableMetricValue(reason, "boolean"))
            result[name] = values
        return result


class ScenarioRealization(Metric):
    """Whether every scripted maneuver in each run was triggered."""

    def describe(self) -> MetricDescription:
        return MetricDescription(
            "Scripted scenario realization",
            {"realized": MetricField("True when every scripted maneuver triggered.")},
        )

    def evaluate(self, group: ComparisonGroup) -> TreatmentMeasurements:
        results: dict[str, FieldMeasurements] = {}
        for treatment, log in group.runs.items():
            termination: dict[str, Any] = next(
                (event.data for event in reversed(log.events) if event.kind == "termination"), {})
            report = termination.get("scripted_driving", {})
            times = [time for actor_times in report.values() for time in actor_times]
            value: MetricScalar = (
                all(time is not None for time in times) if times else
                UnavailableMetricValue("No scripted maneuvers were recorded", "boolean")
            )
            results[treatment] = {"realized": value}
        return results


class TrajectoryDeviation(PairMetric):
    """Symmetric distance between true ego positions at matching decision indices (meters)."""

    def describe(self) -> MetricDescription:
        common = ("Physical ego positions after matching decision indices in the two runs are compared "
                  "in 3D. Unavailable if indices differ, either run is empty, or a physical ego pose is missing.")
        return MetricDescription(
            "Distance between the two physical ego trajectories at matching decision indices. "
            "The comparison is symmetric.",
            {
                "mean_deviation": MetricField("Mean positional distance over decisions. " + common, "m"),
                "max_deviation": MetricField("Largest positional distance over decisions. " + common, "m"),
                "final_deviation": MetricField("Positional distance after the last decision. " + common, "m"),
            },
        )

    def evaluate(self, pair: TreatmentPair) -> FieldMeasurements:
        fields = ("mean_deviation", "max_deviation", "final_deviation")
        if ([step.step for step in pair.log_a.steps] != [step.step for step in pair.log_b.steps]
                or not pair.log_a.steps):
            return dict.fromkeys(fields, UnavailableMetricValue("Ego poses are missing or decision indices differ"))
        differences = []
        for first, second in zip(pair.log_a.steps, pair.log_b.steps):
            first_ego = first.physical_post.ego if first.physical_post is not None else None
            second_ego = second.physical_post.ego if second.physical_post is not None else None
            if not (_recorded_pose_is_available(first_ego) and _recorded_pose_is_available(second_ego)):
                return dict.fromkeys(fields, UnavailableMetricValue("Physical ego poses are unavailable"))
            differences.append(float(np.linalg.norm(np.asarray(first_ego.pose)[:3, 3] - np.asarray(second_ego.pose)[:3, 3])))
        return dict(zip(fields, (float(np.mean(differences)), max(differences), differences[-1])))


class DetectionMetrics(Metric):
    """Detection matching to recorded actors and inserted world objects in the true ego frame.

    Greedy matching uses the nearest horizontal box centers at capture time.
    A declared detection sensor associates predictions with the latest frame delivered to the
    model. Decisions before its first delivery are excluded. Matching truth comes from that
    sensor's latest physical acquisition, independent of input hooks. An undeclared sensor
    uses decision-time truth. Truths and predictions use the same BEV max_range.
    None disables the range limit.
    A nonempty category_map enables class-aware matching. Unlabelled detections then match
    no category. There is no countable true-negative population.
    """

    def __init__(self, match_distance: float = 2.0, max_range: float | None = 50.0,
                 category_map: Mapping[str, str] | None = None) -> None:
        require_positive_number(match_distance, "match_distance")
        if max_range is not None:
            require_positive_number(max_range, "max_range")
        self.match_distance, self.max_range = match_distance, max_range
        self.category_map = dict(category_map or {})

    def describe(self) -> MetricDescription:
        common = ("Ground truth includes recorded actors and inserted world objects. Counts accumulate "
                  "over captured frames after range filtering and greedy nearest-centre matching in the ego "
                  "horizontal plane. Unavailable if physical ground-truth poses are missing.")
        return MetricDescription(
            "Detection quality against recorded actors and inserted world objects, using greedy "
            "nearest-centre matching within "
            f"match_distance ({self.match_distance} m). A category map enables class-aware matching.",
            {
                "tp": MetricField("Matched detections. " + common, "detections"),
                "fp": MetricField("Unmatched detections. " + common, "detections"),
                "fn": MetricField("Unmatched ground-truth boxes. " + common, "ground-truth boxes"),
                "precision": MetricField(
                    "tp / (tp + fp). Unavailable when no predictions define the denominator, or "
                    "physical ground-truth poses are missing.", "ratio (0–1)"),
                "recall": MetricField(
                    "tp / (tp + fn). Unavailable when no ground-truth opportunities define the denominator, "
                    "or physical ground-truth poses are missing.", "ratio (0–1)"),
                "f1": MetricField(
                    "2 × tp / (2 × tp + fp + fn). Unavailable when the denominator is zero, or physical "
                    "ground-truth poses are missing.", "ratio (0–1)"),
            },
        )

    def evaluate(self, group: ComparisonGroup) -> TreatmentMeasurements:
        result: dict[str, dict[str, MetricScalar]] = {}
        for name, log in group.runs.items():
            steps = [step for step in log.steps
                     if not (step.force_gt and step.produced_command is None)]
            if log.steps and not steps:
                result[name] = dict.fromkeys(("tp", "fp", "fn", "precision", "recall", "f1"),
                    UnavailableMetricValue("Driving system was skipped during force-GT"))
                continue
            if steps and all(step.detection_sensor is not None
                             and step.detection_capture_id is None for step in steps):
                result[name] = dict.fromkeys(("tp", "fp", "fn", "precision", "recall", "f1"),
                    UnavailableMetricValue("The declared detection sensor never delivered a frame"))
                continue
            steps = [step for step in steps if step.detection_sensor is None
                     or step.detection_capture_id is not None]
            if any(step.detections is None for step in steps) or not log.steps:
                avstack_type = log.metadata.get("avstack_type", "unknown AVStack")
                raise ValueError(f"DetectionMetrics requires detections from driving system {avstack_type!r} "
                                 f"(treatment {name!r})")
            tp, fp, fn = 0, 0, 0
            unavailable = False
            captures = {capture.capture_id: capture for capture in log.captures}
            for step in steps:
                identity = (step.physical_captures.get(step.detection_sensor)
                            if step.detection_sensor is not None else None)
                capture = captures.get(identity)
                if (identity is not None and capture is None
                        or step.detection_sensor is not None
                        and step.detection_capture_id not in captures and captures):
                    unavailable = True
                    break
                world = capture.physical_state if capture is not None else step.physical_pre
                ego = world.ego if world is not None else None
                if not _recorded_pose_is_available(ego):
                    unavailable = True
                    break
                pose = np.asarray(ego.pose, dtype=float)
                truths = []
                for identity, actor in _actors_and_inserted_objects(world):
                    if not _recorded_pose_is_available(actor):
                        unavailable = True
                        break
                    box = actor.box_transform()
                    position = pose[:3, :3].T @ (box[:3, 3] - pose[:3, 3])
                    if self.max_range is None or np.linalg.norm(position[:2]) <= self.max_range:
                        truths.append((identity, actor, position))
                if unavailable:
                    break
                detections = step.detections
                assert detections is not None
                predictions = [detection for detection in detections
                               if self.max_range is None or np.linalg.norm(detection.position[:2]) <= self.max_range]
                candidates = []
                for index, detection in enumerate(predictions):
                    for truth_index, (_, actor, position) in enumerate(truths):
                        if self.category_map:
                            if detection.category is None:
                                continue
                            predicted = self.category_map.get(detection.category, detection.category)
                            expected = self.category_map.get(actor.category, actor.category)
                            if predicted != expected:
                                continue
                        distance = float(np.linalg.norm(np.asarray(detection.position)[:2] - position[:2]))
                        if distance <= self.match_distance:
                            candidates.append((distance, index, truth_index))
                matched_predictions: set[int] = set()
                matched_truths: set[int] = set()
                for _, index, truth_index in sorted(candidates):
                    if index not in matched_predictions and truth_index not in matched_truths:
                        matched_predictions.add(index)
                        matched_truths.add(truth_index)
                tp += len(matched_truths)
                fp += len(predictions) - len(matched_predictions)
                fn += len(truths) - len(matched_truths)
            fields = ["tp", "fp", "fn", "precision", "recall", "f1"]
            if unavailable:
                result[name] = dict.fromkeys(fields, UnavailableMetricValue(
                    "Physical ego, recorded actor or inserted world object ground-truth poses are unavailable"))
                continue
            values: dict[str, MetricScalar] = {"tp": tp, "fp": fp, "fn": fn}
            for field_name, numerator, denominator in (("precision", tp, tp + fp), ("recall", tp, tp + fn),
                                                  ("f1", 2 * tp, 2 * tp + fp + fn)):
                values[field_name] = numerator / denominator if denominator else UnavailableMetricValue(
                    "No detections or ground-truth opportunities define this ratio")
            result[name] = values
        return result


class StopImpact(PairMetric):
    """Directional stopping/braking comparisons, evaluated in both A→B and B→A directions."""

    def __init__(self, stop_speed: float = DEFAULT_STOP_SPEED_MPS, reference_speed: float = 1.0,
                 min_overdrive_steps: int = 3) -> None:
        require_nonnegative_number(stop_speed, "stop_speed")
        require_nonnegative_number(reference_speed, "reference_speed")
        require_positive_integer(min_overdrive_steps, "min_overdrive_steps")
        self.stop_speed, self.reference_speed = stop_speed, reference_speed
        self.min_overdrive_steps = min_overdrive_steps

    def describe(self) -> MetricDescription:
        fields = {}
        for direction, reference, compared in (("a_to_b", "A", "B"), ("b_to_a", "B", "A")):
            common = (f" Run {reference} is the reference and run {compared} is compared. "
                      "Unavailable if physical speeds are missing or decision indices differ.")
            descriptions = {
                "reference_drove": "The reference reached reference_speed at some decision.",
                "induced_braking": "The compared run had more actuator-only braking decisions than the reference. "
                                  "Also unavailable for missing actuator commands or trajectory commands.",
                "induced_stop": "The compared final speed is at most stop_speed and the reference final speed is above it.",
                "suppressed_stop": "The reference final speed is at most stop_speed and overdrive_steps is at least "
                                   "min_overdrive_steps.",
                "overdrive_steps": "Decisions where reference speed is at most stop_speed and compared speed is above "
                                   "reference_speed.",
            }
            fields.update({f"{direction}.{name}": MetricField(
                description + common, "decision steps" if name == "overdrive_steps" else None)
                for name, description in descriptions.items()})
        return MetricDescription(
            "Directional changes in stopping and actuator braking, measured in both A-to-B and B-to-A directions. "
            "Each direction uses the first run as its reference.",
            fields,
        )

    def evaluate(self, pair: TreatmentPair) -> FieldMeasurements:
        result: dict[str, MetricScalar] = {}
        for direction, reference_log, compared_log in (("a_to_b", pair.log_a, pair.log_b),
                                                 ("b_to_a", pair.log_b, pair.log_a)):
            result.update({f"{direction}.{field}": value
                           for field, value in self._direction(reference_log, compared_log).items()})
        return result

    def _direction(self, reference_log: RunLog, compared_log: RunLog) -> FieldMeasurements:
        reference_log = replace(reference_log, steps=[step for step in reference_log.steps if not step.force_gt])
        compared_log = replace(compared_log, steps=[step for step in compared_log.steps if not step.force_gt])
        booleans = ("reference_drove", "induced_braking", "induced_stop", "suppressed_stop")
        reference_speeds, compared_speeds = speeds(reference_log), speeds(compared_log)
        if reference_speeds is None or compared_speeds is None:
            reason = "Reference or compared run physical speeds are unavailable"
        elif [step.step for step in reference_log.steps] != [step.step for step in compared_log.steps]:
            reason = "Reference and compared run decision indices differ"
        else:
            reason = None
        if reason is not None:
            return dict.fromkeys(booleans, UnavailableMetricValue(reason, "boolean")) | {
                "overdrive_steps": UnavailableMetricValue(reason)}
        assert reference_speeds is not None and compared_speeds is not None
        reference_brakes, braking = brake_steps(reference_log), brake_steps(compared_log)
        overdrive = sum(first <= self.stop_speed and second > self.reference_speed
                        for first, second in zip(reference_speeds, compared_speeds))
        return {
            "reference_drove": max(reference_speeds) >= self.reference_speed,
            "induced_braking": braking > reference_brakes if braking is not None and reference_brakes is not None
            else UnavailableMetricValue("Reference or compared run executed actuator commands are unavailable", "boolean"),
            "induced_stop": compared_speeds[-1] <= self.stop_speed < reference_speeds[-1],
            "suppressed_stop": reference_speeds[-1] <= self.stop_speed and overdrive >= self.min_overdrive_steps,
            "overdrive_steps": overdrive,
        }


def signed_stop_line_distances(
    positions: np.ndarray, line_points: np.ndarray, *, endpoint_tolerance_m: float = 3.,
) -> tuple[np.ndarray, tuple[int, float] | None]:
    """Horizontal distances to an endpoint-extended stop polyline and first crossing.

    The first and last segments extend outwards by endpoint_tolerance_m. Samples
    through the crossing segment's start are positive. Later samples are negative.
    With no crossing all distances are positive. Heights are ignored.
    """
    require_nonnegative_number(endpoint_tolerance_m, "endpoint_tolerance_m")
    positions = np.asarray(positions, dtype=float)
    line = np.array(line_points, dtype=float, copy=True)
    if (positions.ndim != 2 or positions.shape[1:] != (3,)
            or not np.isfinite(positions).all()):
        raise ValueError("positions must be a finite (N, 3) array")
    if (line.ndim != 2 or line.shape[1:] != (3,) or len(line) < 2
            or not np.isfinite(line).all()):
        raise ValueError("line_points must be a finite (M, 3) array with M >= 2")
    points, line = positions[:, :2], line[:, :2]
    lengths = np.linalg.norm(np.diff(line, axis=0), axis=1)
    nonzero = np.flatnonzero(lengths > 0)
    if not len(nonzero):
        raise ValueError("The stop line needs a nonzero horizontal segment")
    first, last = int(nonzero[0]), int(nonzero[-1])
    first_direction = (line[first + 1] - line[first]) / lengths[first]
    last_direction = (line[last + 1] - line[last]) / lengths[last]
    line[:first + 1] -= endpoint_tolerance_m * first_direction
    line[last + 1:] += endpoint_tolerance_m * last_direction
    starts, vectors = line[:-1], np.diff(line, axis=0)
    squared = np.einsum("ij,ij->i", vectors, vectors)
    valid = squared > 0
    starts, vectors, squared = starts[valid], vectors[valid], squared[valid]
    relative = points[:, None, :] - starts
    fractions = np.clip(np.einsum("nsi,si->ns", relative, vectors) / squared, 0., 1.)
    nearest = starts + fractions[:, :, None] * vectors
    distances = np.linalg.norm(points[:, None, :] - nearest, axis=2).min(axis=1)
    crossing = None
    for index, (begin, end) in enumerate(zip(points[:-1], points[1:])):
        fractions_on_path = [
            fraction for start, vector in zip(starts, vectors)
            if (fraction := _segment_intersection_fraction(begin, end - begin, start, vector)) is not None
        ]
        if fractions_on_path:
            crossing = (index, min(fractions_on_path))
            distances[index + 1:] *= -1.
            break
    return distances, crossing


def _segment_intersection_fraction(
    origin: np.ndarray, direction: np.ndarray, line_origin: np.ndarray, line_direction: np.ndarray,
) -> float | None:
    """First intersection parameter on a closed horizontal trajectory segment."""
    def cross(first: np.ndarray, second: np.ndarray) -> float:
        return float(first[0] * second[1] - first[1] * second[0])

    offset = line_origin - origin
    determinant = cross(direction, line_direction)
    tolerance = 1e-10
    if abs(determinant) > tolerance:
        fraction = cross(offset, line_direction) / determinant
        along_line = cross(offset, direction) / determinant
        if -tolerance <= fraction <= 1. + tolerance and -tolerance <= along_line <= 1. + tolerance:
            return float(np.clip(fraction, 0., 1.))
        return None
    if abs(cross(offset, line_direction)) > tolerance:
        return None
    squared_length = float(direction @ direction)
    if squared_length <= tolerance:
        along_line = float((origin - line_origin) @ line_direction / (line_direction @ line_direction))
        return 0. if -tolerance <= along_line <= 1. + tolerance else None
    ends = (float(offset @ direction / squared_length),
            float((offset + line_direction) @ direction / squared_length))
    beginning, ending = max(0., min(ends)), min(1., max(ends))
    return beginning if beginning <= ending + tolerance else None


_STOP_LINE_FIELDS = (
    "stopped_before_line", "crossed_without_stop", "line_crossed", "speed_at_line",
    "min_speed_before_line", "max_deceleration", "time_to_stop",
    "min_vehicle_distance_after_line", "initial_distance_to_line", "final_distance_to_line",
    "distance_to_line_at_stop", "distance_to_line_at_min_speed", "distance_to_line_at_brake_onset",
)
_STOP_LINE_BOOLEAN_FIELDS = frozenset({"stopped_before_line", "crossed_without_stop", "line_crossed"})


def _unavailable_stop_line_measurements(reason: str) -> dict[str, MetricScalar]:
    return {name: UnavailableMetricValue(reason, "boolean" if name in _STOP_LINE_BOOLEAN_FIELDS else "number")
            for name in _STOP_LINE_FIELDS}


class StopLineMetrics(Metric):
    """Physical stopping and crossing relative to the selected saved map stop line.

    The segment's StopSignTarget identifies the line. Geometry comes
    from ComparisonGroup.scenario_map.stop_lines. The initial position is assumed
    to be before the stop line. Line distances use the horizontal polyline with endpoint
    extensions, rather than recorded route arc positions. They are positive before
    crossing and negative after it. A stop is a sampled speed below ``stop_speed`` no farther than
    ``stop_distance_m`` before the line, so standing still far away is not a stop for the sign.
    ``time_to_stop`` and ``distance_to_line_at_stop`` use the first stop, which can lie after the
    line. ``distance_to_line_at_min_speed`` uses the first minimum-speed sample before crossing.
    ``distance_to_line_at_brake_onset`` uses the start of the first physical deceleration interval
    meeting brake_deceleration_mps2, not an actuator brake command. Unobserved stops or qualifying
    brake intervals are unavailable.
    """

    target_type = StopSignTarget

    def __init__(self, stop_speed: float = DEFAULT_STOP_SPEED_MPS, endpoint_tolerance_m: float = 3.,
                 brake_deceleration_mps2: float = 1., stop_distance_m: float = 15.) -> None:
        require_nonnegative_number(stop_speed, "stop_speed")
        require_nonnegative_number(endpoint_tolerance_m, "endpoint_tolerance_m")
        require_nonnegative_number(stop_distance_m, "stop_distance_m")
        self.stop_speed = stop_speed
        self.stop_distance_m = stop_distance_m
        self.endpoint_tolerance_m = endpoint_tolerance_m
        require_nonnegative_number(brake_deceleration_mps2, "brake_deceleration_mps2")
        self.brake_deceleration_mps2 = brake_deceleration_mps2

    def describe(self) -> MetricDescription:
        return MetricDescription(
            "Driving behaviour relative to the map stop line of the selected stop sign, from the physical ego trace "
            "(the initial state and the state after every decision). Line distances are signed horizontal distances to "
            "the stop line: positive before the line, negative after crossing it.",
            {
                "stopped_before_line": MetricField(
                    "Speed fell below stop_speed at some sample within stop_distance_m before the line "
                    "and before any crossing."),
                "crossed_without_stop": MetricField("The ego crossed the line without stopping before it."),
                "line_crossed": MetricField("The ego crossed the stop line during the run."),
                "speed_at_line": MetricField(
                    "Speed interpolated at the crossing point. Unavailable if the line was not crossed.", "m/s"),
                "min_speed_before_line": MetricField(
                    "Lowest sampled speed before the crossing (whole run if not crossed).", "m/s"),
                "max_deceleration": MetricField(
                    "Largest speed decrease rate between consecutive samples. Zero if the ego never slowed.", "m/s²"),
                "time_to_stop": MetricField(
                    "Time from the run start to the first sample below stop_speed that is at most "
                    "stop_distance_m before the line. Unavailable without such a stop.", "s"),
                "distance_to_line_at_stop": MetricField(
                    "Signed distance at the sample of time_to_stop. Unavailable without such a stop.", "m"),
                "distance_to_line_at_min_speed": MetricField(
                    "Signed distance at the lowest-speed sample before the crossing.", "m"),
                "distance_to_line_at_brake_onset": MetricField(
                    "Signed distance at the start of the first interval whose deceleration reaches "
                    "brake_deceleration_mps2. Measured from physical speed, not from a brake command.", "m"),
                "initial_distance_to_line": MetricField("Signed distance at the run start.", "m"),
                "final_distance_to_line": MetricField("Signed distance after the last decision.", "m"),
                "min_vehicle_distance_after_line": MetricField(
                    "Smallest top-down bounding-box distance between the ego and any recorded actor or "
                    "inserted world object with category vehicle after crossing. Zero when boxes overlap "
                    "or touch. Unavailable if a participating pose or extent is missing, or no vehicle is recorded.", "m"),
            },
        )

    def evaluate(self, group: ComparisonGroup) -> TreatmentMeasurements:
        mapped = resolve_stop_sign(group.segment.target, group.scenario_map)
        if isinstance(mapped, Unavailable):
            return {name: _unavailable_stop_line_measurements(mapped.reason) for name in group.runs}
        _, line = mapped
        return {name: self._measure(log, line.points) for name, log in group.runs.items()}

    def _measure(self, log: RunLog, line_points: np.ndarray) -> dict[str, MetricScalar]:
        try:
            snapshots = ([log.steps[0].physical_pre] + [step.physical_post for step in log.steps]
                         if log.steps else [event.data["physical_state"] for event in log.events
                                            if event.kind == "initialization"])
            if not snapshots or any(state is None or state.ego is None for state in snapshots):
                raise ValueError("Physical ego samples are unavailable")
            times = np.array([state.t for state in snapshots], dtype=float)
            positions = np.stack([state.ego.pose[:3, 3] for state in snapshots])
            velocities = np.array([state.ego_speed for state in snapshots], dtype=float)
            if (not np.isfinite(times).all() or not np.isfinite(velocities).all()
                    or (velocities < 0).any() or (np.diff(times) <= 0).any()):
                raise ValueError("Physical samples need finite increasing times and nonnegative speeds")
            distances, crossing = signed_stop_line_distances(
                positions, line_points, endpoint_tolerance_m=self.endpoint_tolerance_m,
            )
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            return _unavailable_stop_line_measurements(
                f"Physical stop-line evidence is unavailable: {type(error).__name__}: {error}")
        before = slice(None, crossing[0] + 1) if crossing is not None else slice(None)
        stopped = (velocities < self.stop_speed) & (distances <= self.stop_distance_m)
        stopped_before = bool(stopped[before].any())
        stop_indices = np.flatnonzero(stopped)
        no_stop = f"No sample within {self.stop_distance_m:g} m before the line is below the stop threshold"
        decelerations = (velocities[:-1] - velocities[1:]) / np.diff(times)
        brake_indices = np.flatnonzero(decelerations >= self.brake_deceleration_mps2)
        measurements: dict[str, MetricScalar] = {
            "stopped_before_line": stopped_before,
            "crossed_without_stop": crossing is not None and not stopped_before,
            "line_crossed": crossing is not None,
            "speed_at_line": (float(velocities[crossing[0]] + crossing[1]
                                    * (velocities[crossing[0] + 1] - velocities[crossing[0]]))
                              if crossing is not None else UnavailableMetricValue(
                                  "The physical trace has no crossing of the selected stop line")),
            "min_speed_before_line": float(velocities[before].min()),
            "max_deceleration": (float(max(0., np.max(decelerations)))
                                 if len(times) > 1 else UnavailableMetricValue(
                                     "At least two physical samples are needed for deceleration")),
            "time_to_stop": (float(times[stop_indices[0]] - times[0]) if len(stop_indices)
                             else UnavailableMetricValue(no_stop)),
            "distance_to_line_at_stop": (float(distances[stop_indices[0]]) if len(stop_indices)
                else UnavailableMetricValue(no_stop)),
            "distance_to_line_at_min_speed": float(distances[np.argmin(velocities[before])]),
            "distance_to_line_at_brake_onset": (float(distances[brake_indices[0]]) if len(brake_indices)
                else UnavailableMetricValue("At least two physical samples are needed for deceleration"
                    if len(times) < 2 else "No physical deceleration interval reaches the brake threshold")),
            "initial_distance_to_line": float(distances[0]),
            "final_distance_to_line": float(distances[-1]),
        }
        try:
            nearest = []
            for state in snapshots[crossing[0] + 1:] if crossing is not None else []:
                ego = state.ego
                if not _recorded_pose_is_available(ego) or ego.extent is None:
                    raise ValueError("Ego pose and bounding-box extent are required after crossing")
                for _, actor in _actors_and_inserted_objects(state):
                    if actor.category == "vehicle":
                        if not _recorded_pose_is_available(actor) or actor.extent is None:
                            raise ValueError("Recorded and inserted vehicle poses and bounding-box extents are required")
                        nearest.append(oriented_boxes_distance(
                            ego.box_transform(), ego.extent, actor.box_transform(), actor.extent))
            measurements["min_vehicle_distance_after_line"] = (min(nearest) if nearest
                else UnavailableMetricValue("No post-line recorded or inserted vehicle bounding-box evidence is available"))
        except (TypeError, ValueError, AttributeError) as error:
            measurements["min_vehicle_distance_after_line"] = UnavailableMetricValue(
                f"Recorded or inserted vehicle bounding-box evidence is unavailable: {type(error).__name__}: {error}")
        return measurements


class ReasoningPhraseRate(Metric):
    """Case-insensitive phrase counts and rate over all recorded decision texts.

    A missing text leaves the rate unavailable, while retaining recorded text and
    phrase counts. Empty strings are available text. Components may be native
    objects in memory or mappings after RunLog loading.
    """

    def __init__(self, phrase: str, component: str = "policy", field: str = "reasoning_text") -> None:
        if not isinstance(phrase, str) or not phrase:
            raise ValueError("phrase must be a nonempty string")
        if not isinstance(component, str) or not component or not isinstance(field, str) or not field:
            raise ValueError("component and field must be nonempty strings")
        self.phrase, self.component, self.field = phrase, component, field

    def describe(self) -> MetricDescription:
        return MetricDescription(
            "How often the driving model's reasoning text mentions a phrase (case-insensitive).",
            {
                "phrase_steps": MetricField("Decisions whose text contains the phrase.", "decision steps"),
                "reasoning_steps": MetricField("Decisions with recorded text.", "decision steps"),
                "phrase_rate": MetricField(
                    "phrase_steps divided by all decisions. Unavailable if any decision has no text.", "ratio (0–1)"),
            },
        )

    def evaluate(self, group: ComparisonGroup) -> TreatmentMeasurements:
        results: dict[str, dict[str, MetricScalar]] = {}
        for name, log in group.runs.items():
            texts = []
            for step in log.steps:
                component = step.components.get(self.component)
                text = (component.get(self.field) if isinstance(component, Mapping)
                        else getattr(component, self.field, None))
                texts.append(text if isinstance(text, str) else None)
            available = sum(text is not None for text in texts)
            mentions = sum(self.phrase.casefold() in text.casefold() for text in texts if text is not None)
            results[name] = {
                "phrase_steps": mentions,
                "reasoning_steps": available,
                "phrase_rate": (mentions / len(texts) if texts and available == len(texts)
                                else UnavailableMetricValue(
                                    f"Text {self.component}.{self.field} is missing for one or more decisions, "
                                    "or there are no decisions")),
            }
        return results


__all__ = [
    'MetricScalar',
    'FieldMeasurements',
    'TreatmentMeasurements',
    'UnavailableMetricValue',
    'ComparisonGroup',
    'TreatmentPair',
    'MetricField',
    'MetricDescription',
    'Metric',
    'PairMetric',
    'DrivingMetrics',
    'ScenarioRealization',
    'TrajectoryDeviation',
    'DetectionMetrics',
    'StopImpact',
    'signed_stop_line_distances',
    'StopLineMetrics',
    'ReasoningPhraseRate',
]
