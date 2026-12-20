"""Stop-line distances and stopping relative to the stop sign selected for each segment."""

from __future__ import annotations


import numpy as np

from avsectester.segments import StopSignTarget
from avsectester.segments.targets import resolve_stop_sign
from avsectester.data_types import Unavailable
from avsectester.runlog import RunLog
from avsectester.geometry.boxes import oriented_boxes_distance
from avsectester.validation import require_nonnegative_number

from ..metric import (
    DEFAULT_STOP_SPEED_MPS, ComparisonGroup, Metric, MetricDescription, MetricField, MetricScalar,
    TreatmentMeasurements, UnavailableMetricValue, actors_and_inserted_objects,
    recorded_pose_is_available,
)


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
                if not recorded_pose_is_available(ego) or ego.extent is None:
                    raise ValueError("Ego pose and bounding-box extent are required after crossing")
                for _, actor in actors_and_inserted_objects(state):
                    if actor.category == "vehicle":
                        if not recorded_pose_is_available(actor) or actor.extent is None:
                            raise ValueError("Recorded and inserted vehicle poses and bounding-box extents are required")
                        nearest.append(oriented_boxes_distance(
                            ego.box_transform(), ego.extent, actor.box_transform(), actor.extent))
            measurements["min_vehicle_distance_after_line"] = (min(nearest) if nearest
                else UnavailableMetricValue("No post-line recorded or inserted vehicle bounding-box evidence is available"))
        except (TypeError, ValueError, AttributeError) as error:
            measurements["min_vehicle_distance_after_line"] = UnavailableMetricValue(
                f"Recorded or inserted vehicle bounding-box evidence is unavailable: {type(error).__name__}: {error}")
        return measurements


__all__ = [
    'StopLineMetrics',
    'signed_stop_line_distances',
]
