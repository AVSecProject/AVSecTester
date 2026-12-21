model scenic.domains.driving.model

from avsectester.datasets.implemented.carla.scenic_scenarios import extend_straight, lane_orientation, route_points, sampled
from avsectester.datasets.implemented.carla.scripted_driving import EgoNear, Maneuver, SetSpeed

param scenario_map = None
param duration_s = 0


def leftTurnConflicts():
    cases = []
    for intersection in network.intersections:
        if not any(signal.isTrafficLight for signal in intersection.signals):
            continue
        for lane in intersection.incomingLanes:
            for turn in lane.maneuvers:
                if turn.type is not ManeuverType.LEFT_TURN:
                    continue
                for other in turn.conflictingManeuvers:
                    if other.type is not ManeuverType.STRAIGHT or other.endLane.road is not lane.road:
                        continue
                    left = turn.connectingLane.centerline.lineString
                    straight = other.connectingLane.centerline.lineString
                    point = left.intersection(straight)
                    if point.geom_type != "Point" or point.is_empty:
                        continue
                    leftOffset, straightOffset = left.project(point), straight.project(point)
                    if leftOffset > 25 or straightOffset > 30:
                        continue
                    if lane.centerline.length + leftOffset < 40:
                        continue
                    if other.startLane.centerline.length + straightOffset < 50:
                        continue
                    cases.append((turn, other, (point.x, point.y), leftOffset, straightOffset))
    return tuple(cases)


def routeForManeuver(scenarioMap, maneuver, position, distance):
    initial = (maneuver.startLane, maneuver.connectingLane, maneuver.endLane)
    return route_points(scenarioMap, extend_straight(initial, position, distance))


def approach(maneuver, conflictOffset, distance):
    line = maneuver.startLane.centerline
    return line.pointAlongBy(line.length + conflictOffset - distance)


def greenSignals(maneuver):
    return {str(signal.openDriveID): "green" for signal in maneuver.intersection.signals
            if signal.isTrafficLight}


egoSpeed = 6
oncomingMaxSpeed = 10
case = Uniform(*leftTurnConflicts())
turn, straight, conflict = case[0], case[1], case[2]
leftOffset, straightOffset = case[3], case[4]
param traffic_lights = sampled(greenSignals)(turn)
egoPosition = sampled(approach)(turn, leftOffset, Range(25, 40))
egoRoute = sampled(routeForManeuver)(
    globalParameters.scenario_map, turn, egoPosition, egoSpeed * globalParameters.duration_s + 20,
)
ego = new Car at egoPosition,
    facing sampled(lane_orientation)(turn.startLane, egoPosition),
    with route egoRoute,
    with speed egoSpeed

startMoving = sampled(Maneuver)(
    when=sampled(EgoNear)(point=conflict, distance_m=Range(15, 25)),
    then=(sampled(SetSpeed)(speed_mps=Range(8, oncomingMaxSpeed)),),
)
oncomingPosition = sampled(approach)(straight, straightOffset, Range(30, 50))
oncomingRoute = sampled(routeForManeuver)(
    globalParameters.scenario_map, straight, oncomingPosition, oncomingMaxSpeed * globalParameters.duration_s + 20,
)
oncoming = new Car at oncomingPosition,
    facing sampled(lane_orientation)(straight.startLane, oncomingPosition),
    with blueprint "vehicle.lincoln.mkz",
    with route oncomingRoute,
    with speed 0,
    with maneuvers (startMoving,)
