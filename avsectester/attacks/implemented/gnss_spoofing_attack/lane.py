"""The position of a vehicle relative to the lane it drives in."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from avsectester.geometry.polylines import project_to_polyline
from avsectester.maps import ScenarioMap


@dataclass(frozen=True)
class LanePosition:
    """Signed offset from the lane center in meters, positive to the left.

    ``left`` is the unit vector to the left of the lane, and ``half_width_m`` half the lane width
    at this place.
    """

    offset_m: float
    left: np.ndarray
    half_width_m: float


def lane_position(scenario_map: ScenarioMap, world_from_vehicle: np.ndarray) -> LanePosition | None:
    """Locate a vehicle in the closest driving lane of its direction, or return None without one."""
    nearest = scenario_map.nearest_driving_lane(world_from_vehicle)
    if nearest is None:
        return None
    lane, position = nearest[0], np.asarray(world_from_vehicle, dtype=float)[:2, 3]
    center = lane.centerline[:, :2]
    closest, index, _ = project_to_polyline(center, position)
    along = center[index + 1] - center[index]
    left = np.array([-along[1], along[0]]) / np.linalg.norm(along)
    edges = [project_to_polyline(edge[:, :2], closest)[0]
             for edge in (lane.left_boundary, lane.right_boundary)]
    return LanePosition(float((position - closest) @ left), left,
                        float(np.linalg.norm(edges[0] - edges[1])) / 2)


__all__ = ['LanePosition', 'lane_position']
