model scenic.domains.driving.model

from avsectester.datasets.scenic_scenarios import extend_straight, lane_orientation, route_points, sampled

param scenario_map = None
param duration_s = 0


def stopLineMidpoints():
    points = []
    for line in globalParameters.scenario_map.stop_lines.values():
        if line.kind == "stop_sign":
            middle = (line.points[0] + line.points[-1]) / 2
            points.append(Vector(float(middle[0]), float(middle[1])))
    return tuple(points)


def straightLanes(position, distance):
    lane = network.laneAt(position, reject=True)
    return extend_straight((lane,), position, distance)


def passesStop(lanes, stop):
    return min(lane.centerline.distanceTo(stop) for lane in lanes) <= 2.0


egoSpeed = 6
stop = Uniform(*stopLineMidpoints())
origin = new Point following roadDirection from stop for -Range(25, 50)
egoLanes = sampled(straightLanes)(origin.position, egoSpeed * globalParameters.duration_s + 20)
require sampled(passesStop)(egoLanes, stop)
egoRoute = sampled(route_points)(globalParameters.scenario_map, egoLanes)
ego = new Car at origin.position,
    facing sampled(lane_orientation)(egoLanes[0], origin.position),
    with route egoRoute,
    with speed egoSpeed
