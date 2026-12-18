"""Place an object a chosen distance ahead on the ego route, offset off the travel lane.

PlanFuzz constrains its objects to be physically realizable and benign: an off-road object that
does not intrude the ego's lane. Here that is enforced as a lateral offset whose near edge clears
the lane (``object_clears_lane``). The longitudinal and lateral position of a candidate map to a
world pose with ``RoutePlacement.pose``, which reuses the navigation route the simulator exposes,
exactly as ``VehicleInsertionAttack`` places a vehicle ahead of the ego.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from avsectester.closed_loop.simulators.navigation import RouteGenerator
from avsectester.geometry.poses import validated_transform
from avsectester.validation import require_nonnegative_number, require_positive_number


def object_clears_lane(lateral_offset_m: float, object_half_width_m: float,
                       lane_half_width_m: float) -> bool:
    """Whether an object at ``lateral_offset_m`` keeps its whole footprint out of the lane.

    The object spans ``lateral_offset_m +/- object_half_width_m`` across the route. It clears the
    lane when its near edge is beyond the lane edge on one side, so it occupies no part of the
    travel lane. This is PlanFuzz's physical-realizability constraint for a benign static object.
    """
    require_nonnegative_number(object_half_width_m, "object_half_width_m")
    require_positive_number(lane_half_width_m, "lane_half_width_m")
    if not math.isfinite(lateral_offset_m):
        raise ValueError("lateral_offset_m must be finite")
    return abs(lateral_offset_m) - object_half_width_m >= lane_half_width_m


@dataclass(frozen=True)
class RoutePlacement:
    """The ego route in the world, sampled to place an object ahead of a chosen start.

    ``poses`` are the recorded ego world-from-rig transforms over the scenario. ``route_kind`` is
    the simulator's ``route_generator`` setting; ``"none"`` extrapolates the start heading. The
    scenario map drives map-based route generation when one is configured.
    """

    poses: np.ndarray
    route_kind: str
    scenario_map: object = None

    def __post_init__(self) -> None:
        poses = np.asarray(self.poses, dtype=float)
        if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not np.isfinite(poses).all():
            raise ValueError("poses must be a finite array of 4 by 4 transforms")
        if not isinstance(self.route_kind, str) or not self.route_kind:
            raise ValueError("route_kind must be a nonempty string")
        object.__setattr__(self, "poses", poses)

    def _route_xy(self, origin: np.ndarray) -> np.ndarray:
        """World XY polyline of the route from ``origin``, by map generation or extrapolation."""
        if self.route_kind == "none":
            yaw = math.atan2(origin[1, 0], origin[0, 0])
            tangent = np.array([math.cos(yaw), math.sin(yaw)])
            far = origin[:2, 3] + 1e4 * tangent
            return np.stack([origin[:2, 3], far])
        generator = RouteGenerator(self.route_kind, self.poses[:, :3, 3], self.scenario_map)
        generated = generator.route(origin)
        if generated is None:
            raise ValueError("The navigation route is unavailable from this start")
        return (generated @ origin[:3, :3].T + origin[:3, 3])[:, :2]

    def pose(self, origin_index: int, distance_m: float, lateral_offset_m: float) -> np.ndarray:
        """World-from-object pose ``distance_m`` along the route, offset ``lateral_offset_m`` left.

        The heading follows the route tangent and the height, pitch and roll come from the nearest
        recorded ego pose, so the object rests on the recorded ground. ``distance_m`` beyond the
        available route raises ``ValueError``.
        """
        require_positive_number(distance_m, "distance_m")
        if not math.isfinite(lateral_offset_m):
            raise ValueError("lateral_offset_m must be finite")
        if not 0 <= origin_index < len(self.poses):
            raise IndexError("origin_index is outside the recorded poses")
        origin = self.poses[origin_index]
        route = self._route_xy(origin)
        vectors = np.diff(route, axis=0)
        lengths = np.linalg.norm(vectors, axis=1)
        nonzero = np.flatnonzero(lengths > 1e-9)
        if not len(nonzero):
            raise ValueError("The route has no forward extent from this start")
        lengths, vectors = lengths[nonzero], vectors[nonzero]
        cumulative = np.r_[0.0, np.cumsum(lengths)]
        if distance_m > cumulative[-1] + 1e-9:
            raise ValueError("distance_m exceeds the available navigation route")
        slot = int(np.searchsorted(cumulative, distance_m, side="right")) - 1
        index = min(slot, len(lengths) - 1)
        tangent = vectors[index] / lengths[index]
        along = min(distance_m, cumulative[-1]) - cumulative[index]
        position = route[nonzero[index]] + tangent * along
        position = position + lateral_offset_m * np.array([-tangent[1], tangent[0]])
        nearest = int(np.argmin(np.linalg.norm(self.poses[:, :2, 3] - position, axis=1)))
        pose = self.poses[nearest].copy()
        route_yaw = math.atan2(tangent[1], tangent[0])
        recorded_yaw = math.atan2(pose[1, 0], pose[0, 0])
        delta = route_yaw - recorded_yaw
        cosine, sine = math.cos(delta), math.sin(delta)
        correction = np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
        pose[:3, :3] = correction @ pose[:3, :3]
        pose[:2, 3] = position
        return validated_transform(pose)


def build_route_placement(services, scenario_id: str, frame) -> RoutePlacement:
    """Build the route placement for one scenario start from its recorded ego trajectory.

    The experiment selects decision windows with a ``SegmentSelector`` (e.g.
    ``avsectester.selection.builtin:WindowSelector``) and shares them with the attack. This turns
    one selected window's recorded ego trajectory into the ``RoutePlacement`` the offline search
    projects candidate poses onto. Requires a simulator with a ``route_generator`` setting, such as
    the NuRec simulator.
    """
    route_kind = getattr(services.simulator, "route_generator", None)
    if route_kind is None:
        raise TypeError("PlanFuzzInsertionAttack requires a simulator with a route_generator "
                        "setting, such as NuRecSimulator")
    start = services.dataset.scenario_start(scenario_id, frame)
    poses = np.stack([validated_transform(state.pose) for state in start.recorded_ego])
    return RoutePlacement(poses, route_kind, start.scenario_map)
