"""Window and object-placement selectors for supplied experiment configurations."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import islice
import math
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np

from avsectester.attacks.insertion.assets import Insertion, PlanarAsset, PlaneAsset, resolve_insertion
from avsectester.attacks.insertion.placement import (
    AttachedPlacement, InsertionTarget, Orientation, WorldPlacement, orientation_from_spec, placement_from_spec,
    validate_attached_mount,
)
from avsectester.attacks.insertion.visibility import estimate_insertion_visibility
from avsectester.closed_loop.simulators.base import SensorView
from avsectester.closed_loop.simulators.navigation import pose_along_route
from avsectester.data_types import Unavailable
from avsectester.datasets import FrameReference
from avsectester.execution.services import RenderRequest
from avsectester.geometry.boxes import oriented_boxes_overlap
from avsectester.geometry.poses import validated_transform
from avsectester.rendering.textures import Texture
from avsectester.segments import ScenarioSegment, WorldPoseTarget
from avsectester.validation import (
    require_nonnegative_number, require_positive_integer, require_positive_number,
)

from ..base import SegmentSelector, SelectionView
from ..split import split_segments, validate_segment_options
from .stop_sign import StopSignSelector


def _start_supported(
    view: SelectionView, frame: FrameReference, *, reserve_deployment: bool = True,
) -> bool:
    check = view.can_start_at if reserve_deployment else view.can_observe_at
    if check(frame.position):
        return True
    view.record_reason("Frame lacks history or deployment space for a run start")
    return False


def _validate_camera_options(sensor: str, min_visible_fraction: float) -> None:
    if not isinstance(sensor, str) or not sensor:
        raise ValueError("sensor must be a nonempty camera name")
    require_nonnegative_number(min_visible_fraction, "min_visible_fraction")
    if min_visible_fraction > 1:
        raise ValueError("min_visible_fraction must be in [0, 1]")


def _clean_view(view: SelectionView, frame: FrameReference, sensor: str) -> SensorView:
    return view.render(RenderRequest(view.scenario_id, frame, sensor)).view


def _visible_fraction(insertion: Insertion, view: SensorView) -> float | None:
    resolved = resolve_insertion(insertion, view.actors, view.ego)
    evidence = estimate_insertion_visibility(resolved, view)
    return None if evidence.visibility is None else evidence.visibility.fraction


@dataclass(frozen=True)
class WindowSelector(SegmentSelector):
    """Take fixed consecutive windows, or the complete timeline from frame zero.

    Omit ``decision_steps`` for a single origin window. Set ``keep_tail`` to retain
    partial fixed windows and ``max_segments`` to limit the number of fixed windows.
    ``placement`` gives every window the same ``InsertionTarget`` without checking visibility,
    which suits scripted scenarios with a known host.
    """

    requires_simulator_services = False

    decision_steps: int | None = None
    keep_tail: bool = False
    max_segments: int | None = None
    placement: AttachedPlacement | WorldPlacement | Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.placement is not None:
            object.__setattr__(self, "placement", placement_from_spec(self.placement))
        if self.decision_steps is not None:
            validate_segment_options(self.decision_steps, self.max_segments, self.keep_tail)
        elif self.keep_tail is not False or self.max_segments is not None:
            raise ValueError("keep_tail and max_segments require fixed decision_steps")

    def select(self, view: SelectionView) -> tuple[ScenarioSegment, ...]:
        if len(view.frames) < 2:
            view.record_reason("No decision interval has a terminal reference frame")
            return ()
        if self.decision_steps is None:
            if not view.can_start_at(0):
                view.record_reason("The full timeline requires a valid start at the scene origin")
                return ()
            windows: tuple[ScenarioSegment, ...] = (
                ScenarioSegment(view.scenario_id, view.frames[0], view.frames[-1]),)
        else:
            windows = tuple(split_segments(
                view.frames, lambda frame: _start_supported(view, frame, reserve_deployment=False),
                decision_steps=self.decision_steps, keep_tail=self.keep_tail,
                can_start=lambda frame: _start_supported(view, frame),
            )[:self.max_segments])
        if self.placement is None:
            return windows
        target = InsertionTarget(placement_from_spec(self.placement))
        return tuple(replace(window, target=target) for window in windows)


class VisibleInsertionSelector(SegmentSelector):
    """Select windows where a placed object's silhouette is visible in a clean camera.

    A world placement can use coordinates relative to the first recorded ego pose.
    Look up attached placements from the clean view at each frame. Visibility uses depth
    when supplied by the simulator, and falls back to actor cuboids.
    """

    def __init__(
        self, *, decision_steps: int, placement: AttachedPlacement | WorldPlacement | Mapping[str, Any],
        assets: PlanarAsset, orientation: Orientation | Mapping[str, Any] | None = None,
        sensor: str = "front", min_visible_fraction: float = 0., max_segments: int | None = None,
        keep_tail: bool = False, placement_relative_to_ego_origin: bool = False,
    ) -> None:
        validate_segment_options(decision_steps, max_segments, keep_tail)
        _validate_camera_options(sensor, min_visible_fraction)
        placement = placement_from_spec(placement)
        if not isinstance(placement_relative_to_ego_origin, bool):
            raise TypeError("placement_relative_to_ego_origin must be boolean")
        if placement_relative_to_ego_origin and not isinstance(placement, WorldPlacement):
            raise ValueError("placement_relative_to_ego_origin requires WorldPlacement")
        self.insertion = Insertion("object", assets, placement, orientation_from_spec(orientation))
        self.placement_relative_to_ego_origin = placement_relative_to_ego_origin
        self.sensor, self.min_visible_fraction = sensor, min_visible_fraction
        self.decision_steps, self.keep_tail, self.max_segments = decision_steps, keep_tail, max_segments

    def select(self, view: SelectionView) -> tuple[ScenarioSegment, ...]:
        if len(view.frames) < 2:
            view.record_reason("No decision interval has a terminal reference frame")
            return ()
        if not view.can_render:
            raise ValueError("Visible insertion selection requires a rendering simulator")
        insertion = self.insertion
        placement = insertion.placement
        if self.placement_relative_to_ego_origin:
            assert isinstance(placement, WorldPlacement)
            ego = view.frame_data(view.frames[0]).ego
            if ego is None:
                raise ValueError("Ego-origin-relative placement requires a reference ego actor")
            point = np.asarray(ego.pose) @ np.r_[placement.position_m, 1.]
            placement = WorldPlacement(tuple(point[:3]))
            insertion = replace(insertion, placement=placement)

        def eligible(frame: FrameReference) -> bool:
            if not _start_supported(view, frame, reserve_deployment=False):
                return False
            clean = _clean_view(view, frame, self.sensor)
            if isinstance(placement, AttachedPlacement) and placement.host not in clean.actors:
                view.record_reason("Insertion host is absent")
                return False
            fraction = _visible_fraction(insertion, clean)
            if fraction is None or fraction <= self.min_visible_fraction:
                view.record_reason("Insertion is not sufficiently visible")
                return False
            return True

        windows = split_segments(
            view.frames, eligible, decision_steps=self.decision_steps, keep_tail=self.keep_tail,
            can_start=lambda frame: _start_supported(view, frame),
        )[:self.max_segments]
        return tuple(replace(window, target=InsertionTarget(placement)) for window in windows)


def _host_windows(
    frames: Sequence[FrameReference], scores: Mapping[int, Mapping[str, float]],
    decision_steps: int, keep_tail: bool, can_start: Callable[[FrameReference], bool],
) -> Iterator[tuple[FrameReference, FrameReference, set[str]]]:
    cursor = 0
    while cursor < len(frames) - 1:
        if not can_start(frames[cursor]):
            cursor += 1
            continue
        common = set(scores.get(frames[cursor].position, {}))
        if not common:
            cursor += 1
            continue
        stop = cursor + 1
        while stop < len(frames) - 1 and stop - cursor < decision_steps:
            shared = common.intersection(scores.get(frames[stop].position, {}))
            if not shared:
                break
            common = shared
            stop += 1
        if stop - cursor == decision_steps or keep_tail:
            yield frames[cursor], frames[stop], common
            cursor = stop
        else:
            cursor += 1


class VisibleHostSelector(SegmentSelector):
    """Select the hosts with the best minimum patch visibility over each window.

    A host must be visible at every decision in the window. ``max_lateral_m`` limits its sideways
    distance from the ego's heading and requires it to be ahead, which selects the lead vehicle on
    a straight road. Candidate order breaks visibility ties. Specify ``assets`` when transparent texture pixels change the silhouette.
    """

    def __init__(
        self, *, decision_steps: int, sensor: str = "front",
        candidate_hosts: Sequence[str] | None = None, hosts_per_window: int = 1,
        width_m: float = 1., height_m: float = .5, anchor: str = "rear_center",
        offset_m: tuple[float, float, float] = (-.01, 0., 0.),
        orientation: Orientation | Mapping[str, Any] | None = None,
        max_distance: float | None = None, min_visible_fraction: float = 0.,
        max_windows: int | None = None, keep_tail: bool = False,
        assets: np.ndarray | str | Path | Texture | None = None,
        max_lateral_m: float | None = None,
    ) -> None:
        validate_segment_options(decision_steps, max_windows, keep_tail)
        require_positive_integer(hosts_per_window, "hosts_per_window")
        _validate_camera_options(sensor, min_visible_fraction)
        if max_distance is not None:
            require_positive_number(max_distance, "max_distance")
        if max_lateral_m is not None:
            require_positive_number(max_lateral_m, "max_lateral_m")
        if candidate_hosts is not None:
            if isinstance(candidate_hosts, (str, bytes)):
                raise TypeError("candidate_hosts must be a sequence of stable host IDs")
            candidate_hosts = tuple(candidate_hosts)
            if (not candidate_hosts
                    or any(not isinstance(host, str) or not host for host in candidate_hosts)
                    or len(set(candidate_hosts)) != len(candidate_hosts)):
                raise ValueError("candidate_hosts must contain unique nonempty stable host IDs")
        self.candidate_hosts, self.hosts_per_window = candidate_hosts, hosts_per_window
        self.sensor, self.max_distance, self.min_visible_fraction = sensor, max_distance, min_visible_fraction
        self.decision_steps, self.keep_tail, self.max_windows = decision_steps, keep_tail, max_windows
        self.max_lateral_m = max_lateral_m
        self.anchor, self.offset_m = anchor, validate_attached_mount(anchor, offset_m)
        self.orientation = (Orientation("follow_host", (0., 0., 180.))
                            if orientation is None else orientation_from_spec(orientation))
        texture = np.full((1, 1, 4), 255, dtype=np.uint8) if assets is None else assets
        self.asset = PlaneAsset(texture, width_m, height_m)

    def select(self, view: SelectionView) -> tuple[ScenarioSegment, ...]:
        if len(view.frames) < 2:
            view.record_reason("No decision interval has a terminal reference frame")
            return ()
        if not view.can_render:
            raise ValueError("Visible host selection requires a rendering simulator")
        scores: dict[int, dict[str, float]] = {}
        order: dict[str, int] = {}
        for frame in view.frames[:-1]:
            if not _start_supported(view, frame, reserve_deployment=False):
                continue
            scores[frame.position] = self._scores(view, _clean_view(view, frame, self.sensor), order)
        windows = _host_windows(
            view.frames, scores, self.decision_steps, self.keep_tail,
            lambda frame: _start_supported(view, frame),
        )
        selected = []
        for start, stop, hosts in islice(windows, self.max_windows):
            minimum = {host: min(scores[pos][host] for pos in range(start.position, stop.position))
                       for host in hosts}
            ranked = sorted(hosts, key=lambda host: (-minimum[host], order[host]))
            for host in ranked[:self.hosts_per_window]:
                placement = AttachedPlacement(host, self.anchor, self.offset_m)
                selected.append(
                    ScenarioSegment(view.scenario_id, start, stop, InsertionTarget(placement)),
                )
        return tuple(selected)

    def _scores(
        self, view: SelectionView, clean: SensorView, order: dict[str, int],
    ) -> dict[str, float]:
        hosts = self.candidate_hosts if self.candidate_hosts is not None else tuple(sorted(clean.actors))
        if not hosts:
            view.record_reason("No candidate hosts are present")
        scores = {}
        for host in hosts:
            order.setdefault(host, len(order))
            if host not in clean.actors:
                view.record_reason("Candidate host is absent")
                continue
            center = clean.actors[host].box_transform()[:3, 3]
            if self.max_distance is not None and (
                np.linalg.norm(center - clean.ego.box_transform()[:3, 3]) > self.max_distance
            ):
                view.record_reason("Candidate host exceeds the maximum distance")
                continue
            if self.max_lateral_m is not None:
                ahead, side = (np.linalg.inv(clean.ego.box_transform()) @ [*center, 1.])[:2]
                if ahead <= 0. or abs(side) > self.max_lateral_m:
                    view.record_reason("Candidate host is not ahead in the ego's lane")
                    continue
            placement = AttachedPlacement(host, self.anchor, self.offset_m)
            insertion = Insertion("patch", self.asset, placement, self.orientation)
            fraction = _visible_fraction(insertion, clean)
            if fraction is None or fraction <= self.min_visible_fraction:
                view.record_reason("Candidate host is not visible enough")
                continue
            scores[host] = fraction
        return scores


@dataclass(frozen=True)
class ClosingVehicleSelector(SegmentSelector):
    """Select the window in which the ego closes in most on the vehicle ahead of it.

    The vehicle must be the nearest one on the recorded ego path at every decision. An ego that
    kept its speed from the start of the window would run into it by at least ``min_overlap_m``
    within the window, so the driving system has to react to this vehicle. The target attaches an
    insertion to the vehicle at ``anchor``. Only recorded motion is read.

    ``max_lateral_m`` is the largest distance of the vehicle's center from the ego path,
    ``gap_range_m`` the allowed distance between both at the start, and ``min_speed_mps`` the
    lowest speed of the ego at the start. ``max_height_m`` excludes taller vehicles.
    """

    requires_simulator_services = False

    decision_steps: int
    min_overlap_m: float = 2.
    max_lateral_m: float = 1.2
    gap_range_m: tuple[float, float] = (5., 35.)
    min_speed_mps: float = 3.
    max_height_m: float | None = None
    min_width_m: float = 1.4
    anchor: str = "rear_center"
    offset_m: tuple[float, float, float] = (-.01, 0., 0.)

    def __post_init__(self) -> None:
        validate_segment_options(self.decision_steps, None, False)
        for name in ("min_overlap_m", "max_lateral_m", "min_speed_mps", "min_width_m"):
            require_positive_number(getattr(self, name), name)
        if self.max_height_m is not None:
            require_positive_number(self.max_height_m, "max_height_m")
        low, high = self.gap_range_m
        require_nonnegative_number(low, "gap_range_m")
        require_positive_number(high - low, "gap_range_m")
        object.__setattr__(self, "gap_range_m", (float(low), float(high)))
        object.__setattr__(self, "offset_m", validate_attached_mount(self.anchor, self.offset_m))

    def select(self, view: SelectionView) -> tuple[ScenarioSegment, ...]:
        recording = view.recorded_ego
        if len(view.frames) <= self.decision_steps or len(recording) != len(view.frames):
            view.record_reason("The recording is shorter than one window")
            return ()
        path = _EgoPath(np.stack([state.box_transform()[:2, 3] for state in recording]))
        gaps = [self._gaps(view, path, position) for position in range(len(view.frames))]
        best: tuple[float, int, str] | None = None
        for start in range(len(view.frames) - self.decision_steps):
            velocity = recording[start].velocity
            speed = 0. if velocity is None else float(np.linalg.norm(np.asarray(velocity)[:2]))
            if not gaps[start] or speed < self.min_speed_mps:
                continue
            host = min(gaps[start], key=lambda name: gaps[start][name])
            window = gaps[start:start + self.decision_steps + 1]
            if not self.gap_range_m[0] <= gaps[start][host] <= self.gap_range_m[1]:
                continue
            if any(not step or min(step, key=step.__getitem__) != host for step in window):
                continue
            times = np.array([frame.timestamp for frame in
                              view.frames[start:start + self.decision_steps + 1]])
            # Path position of the vehicle's rear, against an ego front that keeps its speed.
            rear = np.array([path.driven[start + step] + window[step][host]
                             for step in range(len(window))])
            overlap = float((path.driven[start] + speed * (times - times[0]) - rear).max())
            if overlap >= self.min_overlap_m and (best is None or overlap > best[0]) \
                    and _start_supported(view, view.frames[start]):
                best = overlap, start, host
        if best is None:
            view.record_reason("The ego never closes in on one vehicle for a whole window")
            return ()
        _, start, host = best
        return (ScenarioSegment(
            view.scenario_id, view.frames[start], view.frames[start + self.decision_steps],
            InsertionTarget(AttachedPlacement(host, self.anchor, self.offset_m))),)

    def _gaps(self, view: SelectionView, path: _EgoPath, position: int) -> dict[str, float]:
        """Return the free distance along the path to each vehicle on it at one frame."""
        data = view.frame_data(view.frames[position])
        gaps = {}
        for name, actor in data.actors.items():
            if actor.extent is None or not actor.obstacle or actor.extent[1] < self.min_width_m:
                continue
            if self.max_height_m is not None and actor.extent[2] > self.max_height_m:
                continue
            along, lateral = path.locate(actor.box_transform()[:2, 3])
            ego_length = 0. if data.ego.extent is None else data.ego.extent[0]
            gap = along - path.driven[position] - (actor.extent[0] + ego_length) / 2
            if lateral <= self.max_lateral_m and gap > 0:
                gaps[name] = gap
        return gaps


class _EgoPath:
    """The recorded ego path, continued straight ahead past its end."""

    _EXTENSION_M = 40.
    _MIN_STEP_M = .05

    def __init__(self, positions: np.ndarray) -> None:
        lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        self.driven = np.r_[0., np.cumsum(lengths)]
        moving = np.r_[True, lengths > self._MIN_STEP_M]
        points, self._along = positions[moving], self.driven[moving]
        if len(points) > 1:
            heading = points[-1] - points[max(0, len(points) - 5)]
            points = np.vstack((points, points[-1] + self._EXTENSION_M * heading / np.linalg.norm(heading)))
        self._start, self._step = points[:-1], np.diff(points, axis=0)
        self._length = np.linalg.norm(self._step, axis=1)

    def locate(self, point: np.ndarray) -> tuple[float, float]:
        """Return the path position and the lateral distance of ``point``."""
        if not len(self._start):
            return 0., math.inf
        direction = self._step / self._length[:, None]
        along = np.clip(((point - self._start) * direction).sum(axis=1), 0., self._length)
        distance = np.linalg.norm(point - self._start - along[:, None] * direction, axis=1)
        nearest = int(distance.argmin())
        return float(self._along[nearest] + along[nearest]), float(distance[nearest])


@dataclass(frozen=True)
class RoutePlacementSelector(SegmentSelector):
    """Choose start-relative vehicle poses with forward distance, offset and route heading.

    Horizontal placement follows the simulator's navigation setting. Height and slope come
    from the closest recorded position. Disabled navigation uses the ego's starting heading.

    Two optional checks reject a window when they fail at any of its decisions. They assume that
    the vehicle has the ego's size and keeps its distance ahead of the recorded ego.
    ``max_lane_offset_m`` limits its distance from the center of a driving lane in its direction.
    ``min_gap_m`` is the free length required in front of and behind it.
    """

    requires_simulator_services = False

    decision_steps: int
    distance_m: float = 25.
    time_ahead_s: float = 4.
    lateral_offset_m: float = 0.
    max_segments: int | None = None
    keep_tail: bool = False
    max_lane_offset_m: float | None = None
    min_gap_m: float | None = None

    def __post_init__(self) -> None:
        validate_segment_options(self.decision_steps, self.max_segments, self.keep_tail)
        require_positive_number(self.distance_m, "distance_m")
        require_nonnegative_number(self.time_ahead_s, "time_ahead_s")
        if (isinstance(self.lateral_offset_m, bool) or not isinstance(self.lateral_offset_m, Real)
                or not math.isfinite(self.lateral_offset_m)):
            raise ValueError("lateral_offset_m must be a finite number")
        if self.max_lane_offset_m is not None:
            require_positive_number(self.max_lane_offset_m, "max_lane_offset_m")
        if self.min_gap_m is not None:
            require_nonnegative_number(self.min_gap_m, "min_gap_m")

    def select(self, view: SelectionView) -> tuple[ScenarioSegment, ...]:
        route_kind = view.route_generator
        recording = view.recorded_ego
        if not view.frames or len(recording) != len(view.frames):
            view.record_reason("Vehicle placement requires a complete recorded ego trajectory")
            return ()
        poses = np.stack([validated_transform(state.pose) for state in recording])
        scenario_map = view.scenario_map() if route_kind == "map" else None
        windows = split_segments(
            view.frames, lambda frame: _start_supported(view, frame, reserve_deployment=False),
            decision_steps=self.decision_steps, keep_tail=self.keep_tail,
            can_start=lambda frame: _start_supported(view, frame),
        )
        selected: list[ScenarioSegment] = []
        for segment in windows:
            if self.max_segments is not None and len(selected) == self.max_segments:
                break
            index = segment.start.position
            velocity = np.asarray(recording[index].velocity, dtype=float)
            if velocity.shape != (3,) or not np.isfinite(velocity).all():
                view.record_reason("Vehicle placement requires a finite recorded starting velocity")
                continue
            distance = max(self.distance_m, float(np.linalg.norm(velocity[:2])) * self.time_ahead_s)
            try:
                placement = pose_along_route(route_kind, poses, scenario_map, poses[index], distance,
                                             self.lateral_offset_m)
            except ValueError as error:
                view.record_reason(f"Vehicle placement navigation is unavailable: {error}")
                continue
            if placement is None:
                view.record_reason("Vehicle placement distance exceeds the available navigation route")
                continue
            obstruction = self._obstruction(view, segment, lambda pose: pose_along_route(
                route_kind, poses, scenario_map, pose, distance, self.lateral_offset_m))
            if obstruction is not None:
                view.record_reason(obstruction)
                continue
            matrix = tuple(tuple(map(float, row)) for row in placement)
            selected.append(replace(segment, target=WorldPoseTarget(matrix)))
        return tuple(selected)

    def _obstruction(
        self, view: SelectionView, segment: ScenarioSegment,
        place: Callable[[np.ndarray], np.ndarray | None],
    ) -> str | None:
        """Return why the vehicle cannot drive ahead of the recorded ego, or None."""
        if self.max_lane_offset_m is None and self.min_gap_m is None:
            return None
        lanes = view.scenario_map() if self.max_lane_offset_m is not None else None
        if isinstance(lanes, Unavailable):
            return f"max_lane_offset_m requires a scenario map: {lanes.reason}"
        for position in range(segment.start.position, segment.stop.position):
            ego = view.recorded_ego[position]
            try:
                pose = place(validated_transform(ego.pose))
            except ValueError as error:
                return f"Vehicle placement navigation is unavailable: {error}"
            if pose is None:
                return "The navigation route ends within the window"
            if lanes is not None and self.max_lane_offset_m is not None:
                nearest = lanes.nearest_driving_lane(pose)
                if nearest is None or nearest[1] > self.max_lane_offset_m:
                    return "The vehicle would not stay in a driving lane"
            if self.min_gap_m is not None:
                if ego.extent is None:
                    return "min_gap_m requires the ego's size"
                length, width, height = ego.extent
                footprint = (length + 2 * self.min_gap_m, width, height)
                actors = view.frame_data(view.frames[position]).actors.values()
                if any(oriented_boxes_overlap(pose, footprint, actor.box_transform(),
                                              actor.extent or (0., 0., 0.)) for actor in actors):
                    return "Another object is too close to the vehicle"
        return None


__all__ = [
    "WindowSelector", "StopSignSelector", "VisibleInsertionSelector", "VisibleHostSelector",
    "ClosingVehicleSelector", "RoutePlacementSelector",
]
