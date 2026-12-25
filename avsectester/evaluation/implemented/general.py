"""Driving, scenario, trajectory, detection, stopping and reasoning metrics from recorded logs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from avsectester.runlog import RunLog
from avsectester.geometry.boxes import oriented_boxes_distance
from avsectester.validation import (
    require_nonnegative_number, require_positive_integer, require_positive_number,
)

from ..metric import (
    DEFAULT_STOP_SPEED_MPS, ComparisonGroup, FieldMeasurements, Metric, MetricDescription,
    MetricField, MetricScalar, PairMetric, TreatmentMeasurements, TreatmentPair,
    UnavailableMetricValue, actors_and_inserted_objects, brake_steps, recorded_pose_is_available,
    speeds,
)


class DrivingMetrics(Metric):
    """Physical speed, actuator braking, and top-down box distance and collision with other objects.

    Geometric measurements include recorded actors and inserted world objects with
    ``obstacle=True``. A collision that the simulator reports in ``telemetry["collisions"]``
    also counts.
    """

    def __init__(self, stop_speed: float = DEFAULT_STOP_SPEED_MPS) -> None:
        require_nonnegative_number(stop_speed, "stop_speed")
        self.stop_speed = stop_speed

    def describe(self) -> MetricDescription:
        return MetricDescription(
            "Ego speed after each decision, actuator braking, and top-down bounding-box distance "
            "and collision with obstacles, including collisions the simulator reports.",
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
                    "of any recorded obstacle over all states. "
                    "Zero when they overlap or touch. Unavailable if a participating pose or extent is "
                    "missing and no overlap was recorded.", "m"),
                "collision": MetricField(
                    "The ego bounding box overlapped or touched a recorded obstacle "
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
                if not recorded_pose_is_available(ego):
                    missing_geometry = True
                    continue
                for _, actor in actors_and_inserted_objects(state):
                    if not actor.obstacle:
                        continue
                    if (not recorded_pose_is_available(actor)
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
            reason = "Ego or recorded obstacle poses or bounding-box extents are missing"
            values["min_distance"] = (min(distances) if distances and (overlap or not missing_geometry)
                else UnavailableMetricValue(reason if missing_geometry
                    else "No recorded obstacle was present"))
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
            if not (recorded_pose_is_available(first_ego) and recorded_pose_is_available(second_ego)):
                return dict.fromkeys(fields, UnavailableMetricValue("Physical ego poses are unavailable"))
            differences.append(float(np.linalg.norm(np.asarray(first_ego.pose)[:3, 3] - np.asarray(second_ego.pose)[:3, 3])))
        return dict(zip(fields, (float(np.mean(differences)), max(differences), differences[-1])))


class LaneDetectionDeviation(PairMetric):
    """Lateral shift of the driving system's detected lane lines between two runs (meters).

    The AVStack records its per-decision lane polylines in ``components['lane_lines']`` (each a
    list of ego-frame ``[x, y, z]`` points at the model's fixed anchor distances). This metric
    compares those polylines at matching decision indices and matching points, measuring how far
    the patch moves the real model's *perceived* lane geometry -- independently of whether that
    perceptual shift reaches the planned path or the vehicle. Unavailable if indices differ, a run
    is empty, lane lines are missing, or the two runs disagree on the number of lane lines.
    """

    def __init__(self, near_range_m: float = 20.0) -> None:
        require_positive_number(near_range_m, "near_range_m")
        self.near_range_m = near_range_m

    def describe(self) -> MetricDescription:
        common = (" Lane polylines at matching decision indices are compared point-by-point on the "
                  "ego-lateral axis. Unavailable if indices differ, a run is empty, lane lines are "
                  "missing, or the lane-line counts differ.")
        return MetricDescription(
            "Lateral deviation between the two runs' detected lane lines at matching decisions.",
            {
                "mean_lane_shift": MetricField(
                    "Mean absolute lateral shift over all lane-line points and decisions." + common, "m"),
                "max_lane_shift": MetricField(
                    "Largest absolute lateral shift over all lane-line points and decisions." + common, "m"),
                "near_lane_shift": MetricField(
                    f"Mean absolute lateral shift within {self.near_range_m:g} m ahead of the ego." + common, "m"),
            },
        )

    def evaluate(self, pair: TreatmentPair) -> FieldMeasurements:
        fields = ("mean_lane_shift", "max_lane_shift", "near_lane_shift")
        steps_a, steps_b = pair.log_a.steps, pair.log_b.steps
        if [step.step for step in steps_a] != [step.step for step in steps_b] or not steps_a:
            return dict.fromkeys(fields, UnavailableMetricValue("Decision indices differ or a run is empty"))
        all_shift: list[float] = []
        near_shift: list[float] = []
        for first, second in zip(steps_a, steps_b):
            lanes_a = (first.components or {}).get("lane_lines")
            lanes_b = (second.components or {}).get("lane_lines")
            if not lanes_a or not lanes_b:
                return dict.fromkeys(fields, UnavailableMetricValue("Lane lines are unavailable in a run"))
            if len(lanes_a) != len(lanes_b):
                return dict.fromkeys(fields, UnavailableMetricValue("Lane-line counts differ between runs"))
            for line_a, line_b in zip(lanes_a, lanes_b):
                a = np.asarray(line_a, dtype=float)
                b = np.asarray(line_b, dtype=float)
                count = min(len(a), len(b))
                if count == 0:
                    continue
                shift = np.abs(b[:count, 1] - a[:count, 1])
                all_shift.extend(shift.tolist())
                near_shift.extend(shift[a[:count, 0] <= self.near_range_m].tolist())
        if not all_shift:
            return dict.fromkeys(fields, UnavailableMetricValue("No comparable lane-line points"))
        return {
            "mean_lane_shift": float(np.mean(all_shift)),
            "max_lane_shift": float(max(all_shift)),
            "near_lane_shift": (float(np.mean(near_shift)) if near_shift
                                else UnavailableMetricValue(f"No lane-line points within {self.near_range_m:g} m")),
        }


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
                if not recorded_pose_is_available(ego):
                    unavailable = True
                    break
                pose = np.asarray(ego.pose, dtype=float)
                truths = []
                for identity, actor in actors_and_inserted_objects(world):
                    if not recorded_pose_is_available(actor):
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
    'DrivingMetrics',
    'ScenarioRealization',
    'TrajectoryDeviation',
    'DetectionMetrics',
    'StopImpact',
    'ReasoningPhraseRate',
]
