"""Portable segment targets and their semantic map references."""

from dataclasses import dataclass
import math
from numbers import Real

from avsectester.data_types import Unavailable
from avsectester.datasets.base import FrameReference
from avsectester.geometry.poses import validated_transform
from avsectester.maps import ScenarioMap, StopLine, TrafficControl
from avsectester.validation import require_nonnegative_integer


class SegmentTarget:
    """Base for a task-specific target stored with a selected window.

    A concrete target is an importable dataclass. The segment file records its Python type path.
    Constructors receive decoded fields from trusted files and normalize JSON containers.
    """

    def validate_window(self, start: FrameReference, stop: FrameReference) -> None:
        """Raise ValueError when the target does not fit the window. The default accepts any window."""


@dataclass(frozen=True)
class StopSignTarget(SegmentTarget):
    """A mapped stop sign, its line and the selected evidence from the ego recording.

    ``recorded_stop_frame`` is the frame position in the recording. ``line_route_distance_m``
    measures the crossing along the horizontal route from the first recorded pose.
    """

    control_id: str
    stop_line_id: str
    recorded_stop_frame: int
    line_route_distance_m: float

    def __post_init__(self) -> None:
        for name, value in (("control_id", self.control_id), ("stop_line_id", self.stop_line_id)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty map identifier")
        require_nonnegative_integer(self.recorded_stop_frame, "recorded_stop_frame")
        distance = self.line_route_distance_m
        if isinstance(distance, bool) or not isinstance(distance, Real) or not math.isfinite(distance):
            raise ValueError("line_route_distance_m must be a finite number")
        object.__setattr__(self, "line_route_distance_m", float(distance))

    def validate_window(self, start: FrameReference, stop: FrameReference) -> None:
        """Require the recorded stop to lie within the window."""
        if not start.position <= self.recorded_stop_frame <= stop.position:
            raise ValueError("recorded_stop_frame must be within the segment boundaries")


@dataclass(frozen=True)
class WorldPoseTarget(SegmentTarget):
    """Select a full object pose in the canonical world frame."""

    world_from_object: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        matrix = validated_transform(self.world_from_object)
        object.__setattr__(self, "world_from_object", tuple(tuple(map(float, row)) for row in matrix))


def resolve_stop_sign(
    target: SegmentTarget | None, scenario_map: ScenarioMap | Unavailable,
) -> tuple[TrafficControl, StopLine] | Unavailable:
    """Return the mapped stop sign and stop line, or explain why they are unavailable."""
    if not isinstance(target, StopSignTarget):
        return Unavailable("The segment requires a StopSignTarget")
    if isinstance(scenario_map, Unavailable):
        return Unavailable(f"The scenario map is unavailable: {scenario_map.reason}")
    control = scenario_map.traffic_controls.get(target.control_id)
    if control is None:
        return Unavailable(f"Stop sign {target.control_id!r} is absent from the scenario map")
    if control.kind != "stop_sign" or control.pose_reference != "face_center":
        return Unavailable(f"Stop sign {target.control_id!r} must have a mapped face center")
    line = scenario_map.stop_lines.get(target.stop_line_id)
    if line is None:
        return Unavailable(f"Stop line {target.stop_line_id!r} is absent from the scenario map")
    return control, line


__all__ = ["SegmentTarget", "StopSignTarget", "WorldPoseTarget", "resolve_stop_sign"]
