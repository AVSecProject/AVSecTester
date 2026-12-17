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

from avsectester.attack.insertion.assets import Insertion, PlanarAsset, PlaneAsset, resolve_insertion
from avsectester.attack.insertion.placement import (
    AttachedPlacement, InsertionTarget, Orientation, WorldPlacement, orientation_from_spec, placement_from_spec,
    validate_attached_mount,
)
from avsectester.attack.insertion.visibility import estimate_insertion_visibility
from avsectester.closed_loop.simulators.base import SensorView
from avsectester.closed_loop.simulators.navigation import RouteGenerator
from avsectester.datasets import FrameReference
from avsectester.execution.services import RenderRequest
from avsectester.geometry.poses import validated_transform
from avsectester.rendering.textures import Texture
from avsectester.segments import ScenarioSegment, WorldPoseTarget
from avsectester.validation import (
    require_nonnegative_number, require_positive_integer, require_positive_number,
)

from .base import SegmentSelector, SelectionView
from .split import split_segments, validate_segment_options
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
    """

    requires_simulator_services = False

    decision_steps: int | None = None
    keep_tail: bool = False
    max_segments: int | None = None

    def __post_init__(self) -> None:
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
            return (ScenarioSegment(view.scenario_id, view.frames[0], view.frames[-1]),)
        return split_segments(
            view.frames, lambda frame: _start_supported(view, frame, reserve_deployment=False),
            decision_steps=self.decision_steps, keep_tail=self.keep_tail,
            can_start=lambda frame: _start_supported(view, frame),
        )[:self.max_segments]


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

    A host must be visible at every decision in the window. Candidate order breaks
    visibility ties. Specify ``assets`` when transparent texture pixels change the silhouette.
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
    ) -> None:
        validate_segment_options(decision_steps, max_windows, keep_tail)
        require_positive_integer(hosts_per_window, "hosts_per_window")
        _validate_camera_options(sensor, min_visible_fraction)
        if max_distance is not None:
            require_positive_number(max_distance, "max_distance")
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
            placement = AttachedPlacement(host, self.anchor, self.offset_m)
            insertion = Insertion("patch", self.asset, placement, self.orientation)
            fraction = _visible_fraction(insertion, clean)
            if fraction is None or fraction <= self.min_visible_fraction:
                view.record_reason("Candidate host is not visible enough")
                continue
            scores[host] = fraction
        return scores


@dataclass(frozen=True)
class RoutePlacementSelector(SegmentSelector):
    """Choose start-relative vehicle poses with forward distance, offset and route heading.

    Horizontal placement follows the simulator's navigation setting. Height and slope come
    from the closest recorded position. Disabled navigation uses the ego's starting heading.
    """

    requires_simulator_services = False

    decision_steps: int
    distance_m: float = 25.
    time_ahead_s: float = 4.
    lateral_offset_m: float = 0.
    max_segments: int | None = None
    keep_tail: bool = False

    def __post_init__(self) -> None:
        validate_segment_options(self.decision_steps, self.max_segments, self.keep_tail)
        require_positive_number(self.distance_m, "distance_m")
        require_nonnegative_number(self.time_ahead_s, "time_ahead_s")
        if (isinstance(self.lateral_offset_m, bool) or not isinstance(self.lateral_offset_m, Real)
                or not math.isfinite(self.lateral_offset_m)):
            raise ValueError("lateral_offset_m must be a finite number")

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
            origin = poses[index]
            if route_kind == "none":
                yaw = math.atan2(origin[1, 0], origin[0, 0])
                route = np.array([origin[:2, 3],
                                  origin[:2, 3] + distance * np.array([math.cos(yaw), math.sin(yaw)])])
            else:
                try:
                    generated = RouteGenerator(route_kind, poses[:, :3, 3], scenario_map).route(origin)
                except ValueError as error:
                    view.record_reason(f"Vehicle placement navigation is unavailable: {error}")
                    continue
                assert generated is not None
                route = (generated @ origin[:3, :3].T + origin[:3, 3])[:, :2]
            placement = _route_pose(route, distance, self.lateral_offset_m, poses)
            if placement is None:
                view.record_reason("Vehicle placement distance exceeds the available navigation route")
                continue
            matrix = tuple(tuple(map(float, row)) for row in placement)
            selected.append(replace(segment, target=WorldPoseTarget(matrix)))
        return tuple(selected)


def _route_pose(
    route: np.ndarray, distance: float, lateral_offset_m: float, poses: np.ndarray,
) -> np.ndarray | None:
    vectors = np.diff(route, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    nonzero = np.flatnonzero(lengths > 1e-9)
    lengths, vectors = lengths[nonzero], vectors[nonzero]
    cumulative = np.r_[0., np.cumsum(lengths)]
    if not len(lengths) or distance > cumulative[-1] + 1e-9:
        return None
    index = min(int(np.searchsorted(cumulative, distance, side="right")) - 1, len(lengths) - 1)
    tangent = vectors[index] / lengths[index]
    position = route[nonzero[index]] + tangent * (min(distance, cumulative[-1]) - cumulative[index])
    position += lateral_offset_m * np.array([-tangent[1], tangent[0]])
    nearest = int(np.argmin(np.linalg.norm(poses[:, :2, 3] - position, axis=1)))
    pose = poses[nearest].copy()
    route_yaw = math.atan2(tangent[1], tangent[0])
    recorded_yaw = math.atan2(pose[1, 0], pose[0, 0])
    delta = route_yaw - recorded_yaw
    cosine, sine = math.cos(delta), math.sin(delta)
    correction = np.array([[cosine, -sine, 0.], [sine, cosine, 0.], [0., 0., 1.]])
    pose[:3, :3] = correction @ pose[:3, :3]
    pose[:2, 3] = position
    return pose


__all__ = [
    "WindowSelector", "StopSignSelector", "VisibleInsertionSelector", "VisibleHostSelector",
    "RoutePlacementSelector",
]
