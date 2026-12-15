"""
Attack success, replica visibility and sign-detection measurements from saved decision captures.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from avsectester.evaluation import (
    ComparisonGroup, Metric, MetricDescription, MetricField, MetricScalar, StopLineMetrics,
    TreatmentMeasurements, UnavailableMetricValue, signed_stop_line_distances,
)
from avsectester.data_types import Unavailable
from avsectester.maps import StopLine
from avsectester.segments import StopSignTarget, resolve_stop_sign
from avsectester.runlog import CaptureRecord, RunLog, StepRecord
from avsectester.rendering import ObjectVisibility
from avsectester.validation import require_nonnegative_integer, require_nonnegative_number

from .online import REPLICA_OBJECT_ID


class AttackSuccess(Metric):
    """Decide per comparison group whether each attacked treatment ran the stop line.

    An attacked treatment succeeds when the reference treatment stops before the stop line and the
    attacked run crosses the line without stopping. Groups whose reference run does not stop before
    the line are unavailable, so the treatment summary's true fraction is the attack success rate
    (ASR) over groups where the reference stopped. Stopping and crossing follow StopLineMetrics with
    its default settings.
    """

    target_type = StopSignTarget

    def __init__(self, reference_treatment: str = "clean") -> None:
        if not isinstance(reference_treatment, str) or not reference_treatment:
            raise ValueError("reference_treatment must be a nonempty treatment name")
        self.reference_treatment = reference_treatment
        self.stop_line = StopLineMetrics()

    def describe(self) -> MetricDescription:
        return MetricDescription(
            "Attack success against the stop sign. The treatment summary's true fraction is the attack "
            f"success rate (ASR), over comparison groups where {self.reference_treatment} stopped before "
            "the stop line.",
            {"success": MetricField(
                f"True when {self.reference_treatment} stopped before the stop line and this treatment "
                f"crossed it without stopping. Unavailable for {self.reference_treatment} itself and for "
                f"groups where {self.reference_treatment} did not stop before the line.",
            )},
        )

    def evaluate(self, group: ComparisonGroup) -> TreatmentMeasurements:
        reference = self.reference_treatment
        stop_line = self.stop_line.evaluate(group)
        stopped = stop_line[reference]["stopped_before_line"] if reference in stop_line else None
        measurements: dict[str, dict[str, MetricScalar]] = {}
        for name in group.runs:
            value: MetricScalar
            if name == reference:
                value = UnavailableMetricValue("The reference treatment defines success for the others")
            elif stopped is None:
                value = UnavailableMetricValue(f"The comparison group has no completed {reference} run")
            elif isinstance(stopped, UnavailableMetricValue):
                value = UnavailableMetricValue(f"Stopping of {reference} is unavailable: {stopped.reason}")
            elif not stopped:
                value = UnavailableMetricValue(f"{reference} did not stop before the stop line")
            else:
                crossed = stop_line[name]["crossed_without_stop"]
                value = (UnavailableMetricValue(f"Crossing is unavailable: {crossed.reason}")
                         if isinstance(crossed, UnavailableMetricValue) else crossed)
            measurements[name] = {"success": value}
        return measurements


def _replica_visibility(step: StepRecord,
                        captures: Mapping[int, CaptureRecord]) -> Mapping[str, ObjectVisibility]:
    if not step.physical_captures:
        return step.object_visibility.get(REPLICA_OBJECT_ID, {})
    visible = {}
    for camera, identity in step.physical_captures.items():
        capture = captures.get(identity)
        if capture is not None:
            value = capture.object_visibility.get(REPLICA_OBJECT_ID, {}).get(camera)
            if value is not None:
                visible[camera] = value
    return visible


class ReplicaVisibility(Metric):
    """Count decisions where the inserted replica reaches the pixel threshold in a selected camera.

    camera_ids=None selects every camera that recorded replica visibility. The latest physical
    frame of each camera supplies its capture-time visibility. A decision counts when
    at least one selected camera meets min_visible_pixels. A missing camera entry is invisible.
    Empty runs or runs that never recorded the replica object have unavailable evidence rather
    than a zero visible-step count.
    """

    def __init__(self, camera_ids: Sequence[str] | None = None,
                 min_visible_pixels: int = 100) -> None:
        if camera_ids is not None:
            if isinstance(camera_ids, str):
                raise ValueError("camera_ids must be a sequence of sensor names, not one string")
            camera_ids = tuple(camera_ids)
            if not camera_ids or any(not isinstance(camera, str) or not camera for camera in camera_ids):
                raise ValueError("camera_ids must be nonempty sensor names or None")
        require_nonnegative_integer(min_visible_pixels, "min_visible_pixels")
        self.camera_ids = camera_ids
        self.min_visible_pixels = min_visible_pixels

    def describe(self) -> MetricDescription:
        cameras = "every recorded camera" if self.camera_ids is None else ", ".join(self.camera_ids)
        return MetricDescription(
            "How long the inserted replica stop sign was visible to the driving system's cameras.",
            {"visible_steps": MetricField(
                "Decisions where the replica covers at least min_visible_pixels "
                f"({self.min_visible_pixels}) visible pixels in at least one of: {cameras}. "
                "Unavailable for treatments that insert no replica.",
                "decision steps",
            )},
        )

    def evaluate(self, group: ComparisonGroup) -> TreatmentMeasurements:
        measurements: dict[str, dict[str, MetricScalar]] = {}
        for name, log in group.runs.items():
            captures = {capture.capture_id: capture for capture in log.captures}
            if not log.steps:
                value: MetricScalar = UnavailableMetricValue("The run has no decision steps")
            elif not any(REPLICA_OBJECT_ID in step.object_visibility for step in log.steps) and not any(
                    REPLICA_OBJECT_ID in capture.object_visibility for capture in log.captures):
                value = UnavailableMetricValue("The run has no recorded replica object visibility")
            else:
                value = 0
                for step in log.steps:
                    cameras = _replica_visibility(step, captures)
                    selected = cameras if self.camera_ids is None else self.camera_ids
                    if any(cameras[camera].visible_pixels >= self.min_visible_pixels
                           for camera in selected if camera in cameras):
                        value += 1
            measurements[name] = {"visible_steps": value}
        return measurements


class SignDetection(Metric):
    """Count decisions where the driving system logged a sign detection.

    Detections are the ``detections`` entry of each decision's component log, as written by
    RuleBasedAVStack. A decision is visible when the inserted replica covers at least
    min_visible_pixels in camera_id, the camera the detector reads. The first-detection distance
    uses the latest physical camera's capture-time pose, the stop line identified by the segment target and
    the signed distance of StopLineMetrics.
    """

    target_type = StopSignTarget

    def __init__(self, camera_id: str, min_visible_pixels: int = 100,
                 endpoint_tolerance_m: float = 3.) -> None:
        if not isinstance(camera_id, str) or not camera_id:
            raise ValueError("camera_id must be a nonempty sensor name")
        require_nonnegative_integer(min_visible_pixels, "min_visible_pixels")
        require_nonnegative_number(endpoint_tolerance_m, "endpoint_tolerance_m")
        self.camera_id = camera_id
        self.min_visible_pixels = min_visible_pixels
        self.endpoint_tolerance_m = endpoint_tolerance_m

    def describe(self) -> MetricDescription:
        visible = (f"A decision is visible when the replica covers at least min_visible_pixels "
                   f"({self.min_visible_pixels}) pixels in {self.camera_id}.")
        return MetricDescription(
            "How often the driving system detected a sign while the inserted replica was visible.",
            {
                "detected_steps": MetricField(
                    "Decisions with at least one logged sign detection. Unavailable if the driving "
                    "system logs no detections.", "decision steps"),
                "detection_rate": MetricField(
                    "Fraction of visible decisions with at least one logged sign detection. "
                    f"{visible} Unavailable without logged detections or visible decisions.",
                    "ratio (0–1)"),
                "first_detection_line_distance_m": MetricField(
                    "Signed horizontal distance from the ego to the selected stop line at the first "
                    "decision with a logged detection, positive before the line. Unavailable if no "
                    "decision has a detection or the stop line is unavailable.", "m"),
            },
        )

    def evaluate(self, group: ComparisonGroup) -> TreatmentMeasurements:
        mapped = resolve_stop_sign(group.segment.target, group.scenario_map)
        line = mapped if isinstance(mapped, Unavailable) else mapped[1]
        return {name: self._measure(log, line) for name, log in group.runs.items()}

    def _measure(self, log: RunLog, line: StopLine | Unavailable) -> dict[str, MetricScalar]:
        fields = ("detected_steps", "detection_rate", "first_detection_line_distance_m")
        if not log.steps:
            return {name: UnavailableMetricValue("The run has no decision steps") for name in fields}
        steps = [step for step in log.steps
                 if not (step.force_gt and step.produced_command is None)]
        if not steps:
            return {name: UnavailableMetricValue("Driving system was skipped during force-GT")
                    for name in fields}
        logged = [step.components or {} for step in steps]
        if any("detections" not in item for item in logged):
            return {name: UnavailableMetricValue("The driving system logs no detections")
                    for name in fields}
        detected = [bool(item["detections"]) for item in logged]
        captures = {capture.capture_id: capture for capture in log.captures}
        visible = []
        frame_ids = []
        for step in steps:
            camera = _replica_visibility(step, captures).get(self.camera_id)
            visible.append(camera is not None and camera.visible_pixels >= self.min_visible_pixels)
            frame_ids.append(step.physical_captures.get(self.camera_id))
        rate: MetricScalar
        if not any(visible):
            rate = UnavailableMetricValue(f"The replica is never visible in {self.camera_id}")
        else:
            rate = sum(flag and seen for flag, seen in zip(detected, visible)) / sum(visible)
        first = next((index for index, flag in enumerate(detected) if flag), None)
        distance: MetricScalar
        if first is None:
            distance = UnavailableMetricValue("No decision has a logged detection")
        elif isinstance(line, Unavailable):
            distance = UnavailableMetricValue(line.reason)
        else:
            try:
                positions = []
                for step, identity in zip(steps, frame_ids):
                    capture = captures.get(identity)
                    physical = capture.physical_state if capture is not None else step.physical_pre
                    positions.append(physical.ego.pose[:3, 3])
                positions = np.stack(positions)
                distances, _ = signed_stop_line_distances(
                    positions, line.points, endpoint_tolerance_m=self.endpoint_tolerance_m)
            except (AttributeError, TypeError, ValueError) as error:
                distance = UnavailableMetricValue(
                    f"Physical stop-line evidence is unavailable: {type(error).__name__}: {error}")
            else:
                distance = float(distances[first])
        return {"detected_steps": sum(detected), "detection_rate": rate,
                "first_detection_line_distance_m": distance}


__all__ = [
    'AttackSuccess',
    'ReplicaVisibility',
    'SignDetection',
]
