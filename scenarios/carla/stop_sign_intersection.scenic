model scenic.domains.driving.model

from avsectester.datasets.implemented.carla.scenic_scenarios import extend_straight, lane_orientation, route_points, sampled
from avsectester.geometry.polylines import project_to_polyline, route_crossing_distances
from scenic.core.distributions import RejectionException
import numpy as np

param scenario_map = None
param duration_s = 0


def stopLines():
    return tuple(line for line in globalParameters.scenario_map.stop_lines.values()
                 if line.kind == "stop_sign")


def midpoint(line):
    middle = (line.points[0] + line.points[-1]) / 2
    return Vector(float(middle[0]), float(middle[1]))


def straightLanes(position, distance):
    lane = network.laneAt(position, reject=True)
    return extend_straight((lane,), position, distance)


def passesStop(lanes, stop):
    return min(lane.centerline.distanceTo(stop) for lane in lanes) <= 2.0


def routeEndingAtStop(scenarioMap, lanes, line, position):
    route = np.asarray(route_points(scenarioMap, lanes))
    _, _, start = project_to_polyline(route[:, :2], np.asarray((position[0], position[1])))
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1))]
    crossings = route_crossing_distances(route, line.points, endpoint_tolerance_m=1e-6)
    for crossing in crossings:
        if start < crossing <= lengths[-1] + 1e-8:
            index = int(np.searchsorted(lengths, crossing - 1e-8))
            end = tuple(float(np.interp(crossing, lengths, route[:, axis])) for axis in range(3))
            return (*map(tuple, route[:index]), end)
    raise RejectionException("The sampled route must end on the selected stop line")


egoSpeed = 6
stopLine = Uniform(*stopLines())
stop = sampled(midpoint)(stopLine)
origin = new Point following roadDirection from stop for -Range(25, 50)
egoLanes = sampled(straightLanes)(origin.position, egoSpeed * globalParameters.duration_s + 20)
require sampled(passesStop)(egoLanes, stop)
egoRoute = sampled(routeEndingAtStop)(globalParameters.scenario_map, egoLanes, stopLine, origin.position)
ego = new Car at origin.position,
    facing sampled(lane_orientation)(egoLanes[0], origin.position),
    with route egoRoute,
    with speed egoSpeed
