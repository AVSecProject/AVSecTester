model scenic.domains.driving.model

import math

import numpy as np
from shapely.geometry import Point as XYPoint

from avsectester.datasets.implemented.carla.scenic_scenarios import extend_straight, lane_orientation, route_points, sampled
from avsectester.datasets.implemented.carla.scripted_driving import AheadOfEgo, FollowRoute, Maneuver, SetSpeed
from avsectester.geometry.polylines import project_to_polyline

param scenario_map = None
param duration_s = 0


def eligibleSections():
    # Cut-ins are lane changes on road segments. Junction connectors are not candidates.
    # Scenic 3.1.1 has no public test for fasterLane that does not reject the sample.
    return tuple(section for road in network.roads for lane in road.lanes for section in lane.sections
                 if section._fasterLane is not None)


def straightAhead(route, position):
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


def behindInLane(section, position, distance):
    line = section.centerline
    start = line.lineString.project(XYPoint(position.x, position.y))
    return line.pointAlongBy(max(0, start - distance))


def hasRoomBehind(section, position):
    return section.centerline.lineString.project(XYPoint(position.x, position.y)) >= 15


def extendedRoute(scenarioMap, lane, position, distance):
    return route_points(scenarioMap, extend_straight((lane,), position, distance))


egoSpeed = 6
passingMaxSpeed = 11
section = Uniform(*eligibleSections())
origin = new Point on section.centerline
egoRoute = sampled(extendedRoute)(
    globalParameters.scenario_map, section.lane, origin.position, egoSpeed * globalParameters.duration_s + 20,
)
require sampled(straightAhead)(egoRoute, origin.position)
ego = new Car at origin.position,
    facing sampled(lane_orientation)(section, origin.position),
    with route egoRoute,
    with speed egoSpeed

passingLane = section.fasterLane
require sampled(hasRoomBehind)(passingLane, ego.position)
passingPosition = sampled(behindInLane)(passingLane, ego.position, Range(5, 15))
passingRoute = sampled(extendedRoute)(
    globalParameters.scenario_map, passingLane.lane, passingPosition, passingMaxSpeed * globalParameters.duration_s + 20,
)
merge = sampled(Maneuver)(
    when=sampled(AheadOfEgo)(distance_m=Range(8, 14)),
    then=(sampled(FollowRoute)(route=ego.route), sampled(SetSpeed)(speed_mps=Range(4, 5))),
)
passing = new Car at passingPosition,
    facing sampled(lane_orientation)(passingLane, passingPosition),
    with blueprint "vehicle.lincoln.mkz",
    with route passingRoute,
    with speed Range(9, passingMaxSpeed),
    with maneuvers (merge,)
