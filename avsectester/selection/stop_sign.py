"""Select recorded stops at map signs that pass geometric camera screening."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np

from avsectester.data_types import ActorState, Unavailable
from avsectester.datasets import FrameReference
from avsectester.geometry.cameras import CameraCalibration, camera_ray_mask
from avsectester.geometry.polylines import line_distances, route_crossing_distances
from avsectester.geometry.poses import transform, validated_transform
from avsectester.maps import StopLine, TrafficControl
from avsectester.segments import ScenarioSegment, StopSignTarget
from avsectester.validation import (
    require_nonnegative_integer, require_nonnegative_number, require_positive_number,
)

from .base import SegmentSelector, SelectionView


@dataclass(frozen=True)
class StopSignSelector(SegmentSelector):
    """Select one map stop sign whose recorded approach came to a stop before its line.

    Distances are measured on the horizontal recorded route. The beginning must be
    within the requested approach range and support the configured history and deployment.
    The terminal frame is ``hold_steps`` after the recorded stop, bounded by the recording.

    Require a camera name, a maximum view angle in degrees, a minimum projected sign height in
    pixels and a minimum continuous visible duration in seconds. Use recorded timestamps to
    find an uninterrupted visible span from the selected start through the recorded stop.
    The whole sign face must project into the camera. Occlusion is outside this geometry test.
    A dataset without a recorded ego trajectory needs a running simulator to supply it.
    """

    requires_simulator_services = False

    camera: str
    max_view_angle_deg: float
    min_pixel_height: float
    min_visible_duration_s: float
    approach_m: float = 50.
    hold_steps: int = 20
    min_approach_m: float = 20.
    route_tolerance_m: float = 3.
    max_sign_distance_m: float = 20.
    stop_distance_m: float = 15.
    stop_speed_mps: float = .5
    max_approach_angle_deg: float = 60.

    def __post_init__(self) -> None:
        for name in ("approach_m", "route_tolerance_m", "max_sign_distance_m", "stop_distance_m",
                     "stop_speed_mps", "max_approach_angle_deg"):
            require_positive_number(getattr(self, name), name)
        require_nonnegative_number(self.min_approach_m, "min_approach_m")
        require_nonnegative_integer(self.hold_steps, "hold_steps")
        if self.min_approach_m > self.approach_m:
            raise ValueError("min_approach_m must not exceed approach_m")
        if self.max_approach_angle_deg > 90:
            raise ValueError("max_approach_angle_deg must be at most 90 degrees")
        if not isinstance(self.camera, str) or not self.camera.strip():
            raise ValueError("camera must be a nonempty camera name")
        require_nonnegative_number(self.max_view_angle_deg, "max_view_angle_deg")
        if self.max_view_angle_deg > 90:
            raise ValueError("max_view_angle_deg must be at most 90 degrees")
        require_positive_number(self.min_pixel_height, "min_pixel_height")
        require_positive_number(self.min_visible_duration_s, "min_visible_duration_s")

    def select(self, view: SelectionView) -> tuple[ScenarioSegment, ...]:
        camera = view.camera(self.camera)
        calibration = CameraCalibration(camera.camera, validated_transform(camera.rig_from_camera))
        scenario_map = view.scenario_map()
        if isinstance(scenario_map, Unavailable):
            view.record_reason(f"Scenario map unavailable: {scenario_map.reason}")
            return ()
        frames = view.frames
        if len(frames) < 2:
            view.record_reason("Recording has fewer than two frames")
            return ()
        recording: Sequence[ActorState | None] = view.recorded_ego
        if not recording:
            recording = tuple(view.frame_data(frame).ego for frame in frames)
        if len(recording) != len(frames) or any(
            state is None or state.velocity is None for state in recording
        ):
            view.record_reason("Recording lacks ego pose or velocity")
            return ()
        states = tuple(state for state in recording if state is not None)
        poses = np.stack([state.pose for state in states])
        speeds = np.array([np.linalg.norm(state.velocity) for state in states])
        route = poses[:, :3, 3]
        progress = np.r_[0., np.cumsum(np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1))]
        signs = {identity: control for identity, control in scenario_map.traffic_controls.items()
                 if control.kind == "stop_sign" and control.pose_reference == "face_center"}
        lines = sorted((line for line in scenario_map.stop_lines.values() if line.kind == "stop_sign"),
                       key=lambda line: line.id)
        if not lines:
            view.record_reason("No stop-sign stop lines in the map")
            return ()
        chosen = None
        for line in lines:
            if line_distances(route, line.points).min() >= self.route_tolerance_m:
                view.record_reason(
                    f"Stop line does not intersect the recorded route within {self.route_tolerance_m:g} m",
                )
                continue
            controls = self._controls(line, signs)
            if not controls:
                view.record_reason("Stop line has no associated or nearby entering-side stop sign")
                continue
            crossings = route_crossing_distances(
                route, line.points, endpoint_tolerance_m=self.route_tolerance_m,
            )
            if not crossings:
                view.record_reason("Recording does not cross the candidate stop line")
            for crossing in crossings:
                distances = crossing - progress
                stopped = np.flatnonzero(
                    (distances >= -1e-8) & (distances <= self.stop_distance_m)
                    & (speeds < self.stop_speed_mps),
                )
                if not len(stopped):
                    view.record_reason(
                        f"Recording has no stop below {self.stop_speed_mps:g} m/s within "
                        f"{self.stop_distance_m:g} m before the line",
                    )
                    continue
                recorded_stop = int(stopped[0])
                for control in controls:
                    if not self._faces_approach(view, control, line, poses[recorded_stop]):
                        continue
                    first = next((index for index in range(recorded_stop + 1)
                                  if -1e-8 <= distances[index] <= self.approach_m
                                  and view.can_start_at(frames[index].position)), None)
                    if first is None:
                        view.record_reason("Approach has insufficient past history or deployment space")
                        continue
                    if distances[first] < self.min_approach_m:
                        view.record_reason("Approach starts closer to the line than min_approach_m")
                        continue
                    last = min(recorded_stop + self.hold_steps, len(frames) - 1)
                    if last <= first:
                        view.record_reason("Selected approach has no executable decision interval")
                        continue
                    approach = slice(first, recorded_stop + 1)
                    if not self._screen(
                        view, control, calibration, frames[approach], states[approach], distances[approach],
                    ):
                        continue
                    key = (frames[recorded_stop].position, -float(distances[first]), line.id, control.id)
                    if chosen is None or key < chosen[0]:
                        chosen = key, ScenarioSegment(
                            view.scenario_id, frames[first], frames[last],
                            StopSignTarget(control.id, line.id, frames[recorded_stop].position, crossing),
                        )
        return () if chosen is None else (chosen[1],)

    def _controls(self, line: StopLine, signs: dict[str, TrafficControl]) -> list[TrafficControl]:
        if line.control_id is not None and line.control_id in signs:
            return [signs[line.control_id]]
        midpoint = line.points[:, :2].mean(axis=0)
        candidates = []
        for control in signs.values():
            distance = float(line_distances(control.pose[None, :3, 3], line.points)[0])
            if (distance <= self.max_sign_distance_m
                    and (control.pose[:2, 3] - midpoint) @ control.pose[:2, 0] >= 0.):
                candidates.append((distance, control.id, control))
        return [control for _, _, control in sorted(candidates, key=lambda entry: entry[:2])]

    def _faces_approach(
        self, view: SelectionView, control: TrafficControl, line: StopLine, ego_pose: np.ndarray,
    ) -> bool:
        normal, heading = control.pose[:3, 0], ego_pose[:3, 0]
        alignment = normal @ heading / (np.linalg.norm(normal) * np.linalg.norm(heading))
        cosine = round(math.cos(math.radians(self.max_approach_angle_deg)), 15)
        if alignment >= -cosine:
            view.record_reason("Stop sign does not face the recorded approach")
            return False
        entry_side = (ego_pose[:3, 3] - line.points.mean(axis=0)) @ normal
        if entry_side < -1e-6:
            view.record_reason("Recorded vehicle approaches the stop line from its exit side")
            return False
        return True

    def _screen(
        self, view: SelectionView, control: TrafficControl, calibration: CameraCalibration,
        frames: Sequence[FrameReference], states: tuple[ActorState, ...], line_distances_m: np.ndarray,
    ) -> bool:
        _, width, height = control.extent
        camera = calibration.camera
        corners = transform(control.pose, np.array(
            [(0., y, z) for y in (-width / 2, width / 2) for z in (-height / 2, height / 2)],
        ))
        direction_limit = math.cos(math.radians(self.max_view_angle_deg))
        longest = 0.
        first_visible: float | None = None
        failures: dict[str, int] = {}
        for frame, state, distance in zip(frames, states, line_distances_m, strict=True):
            if distance <= 1e-8:
                first_visible = None
                continue
            world_from_camera = np.asarray(state.pose) @ calibration.rig_from_camera
            to_camera = world_from_camera[:3, 3] - control.pose[:3, 3]
            to_camera_length = np.linalg.norm(to_camera)
            if (to_camera_length == 0
                    or control.pose[:3, 0] @ to_camera < direction_limit * to_camera_length):
                reason = "face angle"
            else:
                optical = transform(np.linalg.inv(world_from_camera), corners)
                if not camera_ray_mask(camera, optical).all():
                    reason = "outside camera field of view"
                else:
                    pixels = camera.project(optical)
                    if ((pixels < 0).any() or (pixels > (camera.width, camera.height)).any()
                            or not np.isfinite(pixels).all()):
                        reason = "outside image bounds"
                    elif np.ptp(pixels[:, 1]) < self.min_pixel_height:
                        reason = "below minimum pixel height"
                    else:
                        reason = None
            if reason is None:
                if first_visible is None:
                    first_visible = frame.timestamp
                visible_s = frame.timestamp - first_visible
                if visible_s >= self.min_visible_duration_s or math.isclose(
                    visible_s, self.min_visible_duration_s, rel_tol=1e-9,
                ):
                    return True
                longest = max(longest, visible_s)
            else:
                failures[reason] = failures.get(reason, 0) + 1
                first_visible = None
        breakdown = ", ".join(f"{reason}: {count}" for reason, count in failures.items())
        view.record_reason(
            f"Sign {control.id!r} in camera {self.camera!r} is visible for at most {longest:g} s "
            f"during the recorded approach, requires {self.min_visible_duration_s:g} s"
            + (f" ({breakdown})" if breakdown else ""),
        )
        return False


__all__ = ["StopSignSelector"]
