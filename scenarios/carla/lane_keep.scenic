model scenic.domains.driving.model

import math

import numpy as np

from avsectester.datasets.implemented.carla.scenic_scenarios import extend_straight, lane_orientation, route_points, sampled
from avsectester.geometry.polylines import project_to_polyline

param scenario_map = None
param duration_s = 0


def straightAhead(route, position):
    # Require the nominal route to run straight for the stretch the ego covers, so the
    # recorded ego trajectory keeps a single lane. A lane-keeping driving system is only
    # meaningfully challenged on a straight approach, and the road patch target is placed
    # ahead along that heading.
    points = np.asarray(route)[:, :2]
    _, _, start = project_to_polyline(points, np.asarray((position.x, position.y)))
    deltas = np.diff(points, axis=0)
    lengths = np.linalg.norm(deltas, axis=1)
    ends = np.cumsum(lengths)
    end = start + 60
    if end > ends[-1]:
        return False
    ahead = (ends > start) & (np.r_[0.0, ends[:-1]] < end)
    directions = deltas[ahead] / lengths[ahead, None]
    return bool(np.all(directions.dot(directions[0]) > math.cos(math.radians(10))))


def extendedRoute(scenarioMap, lane, position, distance):
    return route_points(scenarioMap, extend_straight((lane,), position, distance))


# A single ego vehicle drives straight down one lane. No other actors: the lane patch attack
# only needs the recorded ego approach, and leaving the scene otherwise empty keeps the
# openpilot forward view unobstructed. The speed keeps the route that covers openpilot's
# five-second history plus the decision window within a straight Town10HD stretch (~62 m at
# the 7 s recipe duration, just past the 60 m straightAhead check).
egoSpeed = 6
sections = tuple(section for road in network.roads for lane in road.lanes for section in lane.sections)
section = Uniform(*sections)
origin = new Point on section.centerline
egoRoute = sampled(extendedRoute)(
    globalParameters.scenario_map, section.lane, origin.position, egoSpeed * globalParameters.duration_s + 20,
)
require sampled(straightAhead)(egoRoute, origin.position)
ego = new Car at origin.position,
    facing sampled(lane_orientation)(section, origin.position),
    with route egoRoute,
    with speed egoSpeed
