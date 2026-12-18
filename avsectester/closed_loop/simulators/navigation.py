"""Navigation intentions derived from a scenario's map or recorded ego trajectory.

Map routes follow AlpaSim's lane-consistency and centerline-extension rules. Navigation is
recomputed from the actual ego pose and never constrains the simulated vehicle's motion.
"""
from __future__ import annotations

from collections.abc import Sequence
from numbers import Real
from typing import TYPE_CHECKING
import math

import numpy as np

from avsectester.data_types import Unavailable
from avsectester.geometry.polylines import project_to_polyline
from avsectester.geometry.poses import validated_transform
from avsectester.maps import Lane, ScenarioMap
from avsectester.validation import require_positive_number

if TYPE_CHECKING:
    from avsectester.datasets.base import ScenarioStart


def _route_points(start: ScenarioStart | None) -> tuple[tuple[float, ...], ...]:
    return () if start is None else tuple(tuple(np.asarray(state.pose)[:3, 3])
                                          for state in start.recorded_ego)


def route_for_start(kind: str, start: ScenarioStart | None) -> RouteGenerator:
    """Build the route of a run from the complete recorded ego trajectory and map of ``start``."""
    return RouteGenerator(kind, _route_points(start), None if start is None else start.scenario_map)


class RouteStartCheck:
    """Reuse the last validation across start frames on the same recorded route and map."""

    def __init__(self) -> None:
        self._last: tuple[str, tuple[tuple[float, ...], ...],
                          ScenarioMap | Unavailable | None, str | None] | None = None

    def failure(self, kind: str, start: ScenarioStart) -> str | None:
        """Return why the route cannot be built from ``start``, or None when it can."""
        points = _route_points(start)
        scenario_map = start.scenario_map
        last = self._last
        if last is not None and last[0] == kind and last[1] == points and last[2] is scenario_map:
            return last[3]
        try:
            route_for_start(kind, start)
        except ValueError as error:
            reason: str | None = str(error)
        else:
            reason = None
        self._last = (kind, points, scenario_map, reason)
        return reason


def _tangent(points: np.ndarray, *, at_end: bool = False) -> np.ndarray:
    vectors = np.diff(points[:, :2], axis=0)
    nonzero = np.flatnonzero(np.linalg.norm(vectors, axis=1) > 1e-9)
    if not len(nonzero):
        return np.array([1.0, 0.0])
    vector = vectors[nonzero[-1] if at_end else nonzero[0]]
    return vector / np.linalg.norm(vector)


def _check_foldback(points: np.ndarray) -> None:
    vectors = np.diff(points, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    for index in range(len(vectors) - 1):
        if lengths[index] < 1e-3 or lengths[index + 1] < 1e-3:
            continue
        cosine = np.dot(vectors[index], vectors[index + 1]) / (lengths[index] * lengths[index + 1])
        if cosine < math.cos(math.radians(150)):
            raise ValueError("Navigation route folds back on itself by more than 150 degrees")


class RouteGenerator:
    """Generate 20 ego-frame navigation points spaced ``80 / 19`` meters apart.

    ``kind`` is ``map``, ``recorded`` or ``none``. ``recorded_points`` contains canonical-world
    positions in recording order. Map routes use only driving lanes, project the recording
    onto a consistent lane sequence and extend along the most aligned successor. Recorded
    routes end at the recorded support. Short routes repeat their final point. Disabled
    navigation returns ``None``. Each simulator runtime owns an independent instance.
    """

    def __init__(
        self, kind: str, recorded_points: Sequence[Sequence[float]] | np.ndarray,
        scenario_map: ScenarioMap | Unavailable | None,
    ) -> None:
        if kind not in {"map", "recorded", "none"}:
            raise ValueError("route_generator must be 'map', 'recorded' or 'none'")
        self.kind = kind
        self._lanes: dict[str, Lane] = {}
        self._current_lane: str | None = None
        self._points = np.empty((0, 3), dtype=float)
        if kind == "none":
            return
        points = np.array(recorded_points, dtype=float, copy=True)
        if points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 2 or not np.isfinite(points).all():
            raise ValueError("Navigation requires at least two finite recorded world positions")
        if kind == "map":
            if isinstance(scenario_map, ScenarioMap):
                self._lanes = {identity: lane for identity, lane in scenario_map.lanes.items()
                               if lane.lane_type == "driving"}
            if not self._lanes:
                raise ValueError("Map navigation requires an available map with driving lanes. "
                                 "Choose route_generator='recorded' or 'none'")
            points = self._map_points(points)
        kept = [points[0]]
        for point in points[1:]:
            if np.linalg.norm(point - kept[-1]) >= 0.2:
                kept.append(point)
        self._points = np.asarray(kept)
        _check_foldback(self._points)

    def _map_points(self, points: np.ndarray) -> np.ndarray:
        candidates: list[list[str]] = []
        heading = 0.0
        for index, point in enumerate(points):
            if index + 1 < len(points):
                motion = points[index + 1, :2] - point[:2]
                if np.linalg.norm(motion) > 1e-2:
                    heading = math.atan2(motion[1], motion[0])
            choices: list[str] = []
            nearest = None
            for identity, lane in self._lanes.items():
                projection, segment, _ = project_to_polyline(lane.centerline, point)
                distance = float(np.linalg.norm(projection - point))
                if nearest is None or distance < nearest[0]:
                    nearest = (distance, identity)
                tangent = lane.centerline[segment + 1, :2] - lane.centerline[segment, :2]
                lane_heading = math.atan2(tangent[1], tangent[0])
                difference = abs(math.atan2(math.sin(heading - lane_heading),
                                            math.cos(heading - lane_heading)))
                if distance <= 4.0 and difference <= math.pi / 8:
                    choices.append(identity)
            assert nearest is not None
            candidates.append(choices or [nearest[1]])
        selected = [self._consistent_lane(candidates)]
        for index in range(1, len(candidates)):
            previous = selected[-1]
            if previous in candidates[index]:
                selected.append(previous)
                continue
            continuations = [identity for identity in candidates[index]
                             if identity in self._lanes[previous].successors]
            selected.append(continuations[0] if len(continuations) == 1
                            else self._consistent_lane(candidates[index:]))
        projected = []
        for index, (point, identity) in enumerate(zip(points, selected)):
            projection, _, _ = project_to_polyline(self._lanes[identity].centerline, point)
            if np.linalg.norm(projection - point) > 10.0:
                raise ValueError(f"Recorded waypoint {index} projects more than 10 m from the map route")
            projected.append(projection)
        self._current_lane = selected[-1]
        return np.asarray(projected)

    @staticmethod
    def _consistent_lane(candidates: list[list[str]]) -> str:
        potential = candidates[0].copy()
        for upcoming in candidates[1:]:
            if len(potential) == 1:
                break
            for identity in potential.copy():
                if identity not in upcoming:
                    potential.remove(identity)
                    if len(potential) == 1:
                        return potential[0]
        return potential[0]

    def _extend(self) -> bool:
        stalled: set[str] = set()
        while self._current_lane is not None and self._current_lane not in stalled:
            identity = self._current_lane
            stalled.add(identity)
            lane = self._lanes[identity]
            _, segment, _ = project_to_polyline(lane.centerline, self._points[-1])
            extra = []
            last = self._points[-1]
            for point in lane.centerline[segment + 1:]:
                if np.linalg.norm(point - last) > 1e-9:
                    extra.append(point)
                    last = point
            successors = [self._lanes[value] for value in sorted(lane.successors)
                          if value in self._lanes]
            self._current_lane = None
            if successors:
                direction = _tangent(lane.centerline, at_end=True)
                self._current_lane = min(successors, key=lambda successor: math.acos(float(
                    np.clip(direction @ _tangent(successor.centerline), -1.0, 1.0)))).id
            if extra:
                self._points = np.vstack((self._points, extra))
                _check_foldback(self._points)
                return True
        self._current_lane = None
        return False

    def route(self, world_from_ego: np.ndarray) -> np.ndarray | None:
        """Return forward navigation from the actual ego projection, in ego axes, with z=0."""
        pose = validated_transform(world_from_ego)
        if self.kind == "none":
            return None
        point = pose[:3, 3]
        _, _, start_distance = project_to_polyline(self._points, point)
        lengths = np.linalg.norm(np.diff(self._points, axis=0), axis=1)
        total = float(lengths.sum())
        while self.kind == "map" and total - start_distance < 80.0:
            if not self._extend():
                break
            _, _, start_distance = project_to_polyline(self._points, point)
            lengths = np.linalg.norm(np.diff(self._points, axis=0), axis=1)
            new_total = float(lengths.sum())
            if new_total <= total + 1e-9:
                break
            total = new_total
        cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
        distances = start_distance + np.arange(20) * (80.0 / 19.0)
        sampled = np.column_stack([np.interp(distances, cumulative, self._points[:, axis])
                                   for axis in range(3)])
        ego_points = (sampled - pose[:3, 3]) @ pose[:3, :3]
        ego_points[:, 2] = 0.0
        return ego_points


def pose_along_route(
    kind: str, recorded_poses: Sequence[np.ndarray] | np.ndarray,
    scenario_map: ScenarioMap | Unavailable | None, world_from_ego: np.ndarray,
    distance_m: float, lateral_offset_m: float = 0.,
) -> np.ndarray | None:
    """Return the world pose ``distance_m`` along the navigation route ahead of ``world_from_ego``.

    ``kind``, the recorded ego poses and ``scenario_map`` define the route as in
    ``RouteGenerator``. Disabled navigation follows the heading of ``world_from_ego``. Distance
    is measured along the horizontal route from its first point. The pose lies
    ``lateral_offset_m`` to the left of the route and faces along it. Height, pitch and roll come
    from the horizontally nearest recorded pose. Returns None when the route is shorter than
    ``distance_m``. Raises ``ValueError`` when the route cannot be generated.
    """
    require_positive_number(distance_m, "distance_m")
    if (isinstance(lateral_offset_m, bool) or not isinstance(lateral_offset_m, Real)
            or not math.isfinite(lateral_offset_m)):
        raise ValueError("lateral_offset_m must be a finite number")
    if not len(recorded_poses):
        raise ValueError("Route placement requires at least one recorded ego pose")
    poses = np.stack([validated_transform(pose) for pose in recorded_poses])
    origin = validated_transform(world_from_ego)
    generated = RouteGenerator(kind, poses[:, :3, 3], scenario_map).route(origin)
    if generated is None:
        yaw = math.atan2(origin[1, 0], origin[0, 0])
        route = np.array([origin[:2, 3],
                          origin[:2, 3] + distance_m * np.array([math.cos(yaw), math.sin(yaw)])])
    else:
        route = (generated @ origin[:3, :3].T + origin[:3, 3])[:, :2]
    vectors = np.diff(route, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    nonzero = np.flatnonzero(lengths > 1e-9)
    lengths, vectors = lengths[nonzero], vectors[nonzero]
    cumulative = np.r_[0., np.cumsum(lengths)]
    if not len(lengths) or distance_m > cumulative[-1] + 1e-9:
        return None
    index = min(int(np.searchsorted(cumulative, distance_m, side="right")) - 1, len(lengths) - 1)
    tangent = vectors[index] / lengths[index]
    position = route[nonzero[index]] + tangent * (min(distance_m, cumulative[-1]) - cumulative[index])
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
    return validated_transform(pose)


__all__ = [
    'RouteGenerator',
    'RouteStartCheck',
    'route_for_start',
    'pose_along_route',
]
