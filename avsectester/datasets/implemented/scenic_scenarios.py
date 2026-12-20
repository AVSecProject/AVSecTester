"""Sample Scenic driving programs into CARLA recipes without starting a simulator."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
import math
from pathlib import Path
import random
from typing import Any, TypeVar

import numpy as np
import yaml

from avsectester.data_types import ActorState, Unavailable
from avsectester.datasets.implemented.carla import CarlaRecipe, PrescribedMotion
from avsectester.datasets.implemented.scripted_driving import ScriptedDriving
from avsectester.geometry.polylines import project_to_polyline
from avsectester.geometry.poses import make_pose, rotation_matrix
from avsectester.maps import ScenarioMap, read_opendrive
from avsectester.validation import (
    require_nonnegative_integer, require_nonnegative_number, require_positive_integer,
    require_positive_number,
)


_T = TypeVar("_T")
_SPAWN_CLEARANCE_M = 0.5
_NOMINAL_DECELERATION_MPS2 = 3.0
_MAX_LANE_DISTANCE_M = 4.0
_MIN_LANE_DIRECTION_COSINE = math.cos(math.pi / 8)
_MAX_LANE_HEIGHT_SPREAD_M = 1.0
_MAX_ROUTE_DISTANCE_M = 2.0


def sampled(constructor: Callable[..., _T]) -> Callable[..., _T]:
    """Call a constructor with the concrete values sampled by Scenic for each scene."""
    from scenic.core.distributions import distributionFunction

    return distributionFunction(constructor)


def lane_orientation(lane: Any, position: Sequence[float]) -> Any:
    """Return the selected Scenic lane or lane section's orientation at a position.

    Use ``facing sampled(lane_orientation)(lane, position)`` with sampled positions or lanes.
    """
    return lane.orientation[position]


class _RoadElevation:
    def __init__(self, scenario_map: ScenarioMap) -> None:
        lanes = [lane.centerline for lane in scenario_map.lanes.values()
                 if lane.lane_type == "driving"]
        if not lanes:
            raise ValueError("Scenic route elevation requires mapped driving lanes")
        starts = np.concatenate([line[:-1] for line in lanes])
        deltas = np.concatenate([np.diff(line, axis=0) for line in lanes])
        lengths = np.linalg.norm(deltas[:, :2], axis=1)
        lane_ids = np.repeat(np.arange(len(lanes)), [len(line) - 1 for line in lanes])
        usable = lengths > 0
        self.starts = starts[usable]
        self.deltas = deltas[usable]
        self.lengths = lengths[usable]
        self.lane_ids = lane_ids[usable]
        starts_xy = self.starts[:, :2]
        ends_xy = starts_xy + self.deltas[:, :2]
        self.lower_xy = (np.minimum(starts_xy, ends_xy) - _MAX_LANE_DISTANCE_M).T
        self.upper_xy = (np.maximum(starts_xy, ends_xy) + _MAX_LANE_DISTANCE_M).T

    def at(self, xy: np.ndarray, direction: np.ndarray) -> float:
        x, y = xy
        x_min, y_min = self.lower_xy
        x_max, y_max = self.upper_xy
        nearby = (x_min <= x) & (x <= x_max) & (y_min <= y) & (y <= y_max)
        starts = self.starts[nearby]
        deltas = self.deltas[nearby]
        lengths = self.lengths[nearby]
        offsets = xy - starts[:, :2]
        planar_deltas = deltas[:, :2]
        aligned = (np.einsum("ij,j->i", planar_deltas, direction)
                   >= lengths * _MIN_LANE_DIRECTION_COSINE)
        fraction = np.clip(np.sum(offsets * planar_deltas, axis=1) / lengths**2, 0, 1)
        distances2 = np.sum((fraction[:, None] * planar_deltas - offsets)**2, axis=1)
        candidates = np.flatnonzero(aligned & (distances2 <= _MAX_LANE_DISTANCE_M**2))
        if candidates.size == 0:
            raise ValueError(
                f"No direction-compatible driving lane within {_MAX_LANE_DISTANCE_M:g} m "
                f"of {tuple(map(float, xy))}")
        ranked = candidates[np.argsort(distances2[candidates], kind="stable")]
        _, closest_by_lane = np.unique(self.lane_ids[nearby][ranked], return_index=True)
        selected = ranked[closest_by_lane]
        heights = starts[:, 2] + fraction * deltas[:, 2]
        if np.ptp(heights[selected]) > _MAX_LANE_HEIGHT_SPREAD_M:
            raise ValueError(
                f"Driving lane heights differ by more than {_MAX_LANE_HEIGHT_SPREAD_M:g} m "
                f"at {tuple(map(float, xy))}")
        return float(heights[ranked[0]])


_elevation_cache: tuple[ScenarioMap, _RoadElevation] | None = None


def _road_elevation(scenario_map: ScenarioMap) -> _RoadElevation:
    global _elevation_cache
    if _elevation_cache is None or _elevation_cache[0] is not scenario_map:
        _elevation_cache = scenario_map, _RoadElevation(scenario_map)
    return _elevation_cache[1]


def extend_straight(
    lanes: Sequence[Any], position: Sequence[float], distance_m: float,
) -> tuple[Any, ...]:
    """Extend a lane sequence to cover the given distance ahead of the position.

    Project the position's horizontal coordinates onto the first lane to find the start.
    When several straight maneuvers are available, take the smallest heading change.
    Scenic resamples when there is no straight continuation. Use ``sampled(extend_straight)``
    for randomly selected lanes, positions or distances.
    """
    from scenic.core.distributions import RejectionException
    from scenic.domains.driving.roads import ManeuverType

    require_nonnegative_number(distance_m, "distance_m")
    if not lanes:
        raise ValueError("Straight route extension requires at least one lane")
    centerline = np.asarray([(point[0], point[1]) for point in lanes[0].centerline.points],
                            dtype=float)
    _, _, offset = project_to_polyline(centerline, np.asarray(position[:2], dtype=float))
    length_m = offset + distance_m
    route = list(lanes)
    covered = sum(lane.centerline.length for lane in route)
    while covered < length_m:
        lane = route[-1]
        straight = [maneuver for maneuver in lane.maneuvers if maneuver.type is ManeuverType.STRAIGHT]
        if not straight:
            raise RejectionException("No straight continuation covers the requested route length")
        last, end = lane.centerline.points[-2:]
        heading = math.atan2(end[1] - last[1], end[0] - last[0])

        def heading_change(maneuver):
            start, next_point = maneuver.endLane.centerline.points[:2]
            yaw = math.atan2(next_point[1] - start[1], next_point[0] - start[0])
            return abs(math.remainder(yaw - heading, math.tau))

        next_maneuver = min(straight, key=heading_change)
        continuation = [next_maneuver.endLane]
        if next_maneuver.connectingLane is not None:
            continuation.insert(0, next_maneuver.connectingLane)
        additional = sum(lane.centerline.length for lane in continuation)
        if additional <= 0:
            raise RejectionException("Straight continuation has zero length")
        route.extend(continuation)
        covered += additional
    return tuple(route)


def route_points(
    scenario_map: ScenarioMap, lanes: Sequence[Any],
) -> tuple[tuple[float, float, float], ...]:
    """Join Scenic lane centerlines in travel order and fill in road elevation.

    At each join, discard the new lane's leading points until one advances in the direction
    of the preceding retained segment. Adjacent duplicate points are also skipped.
    In a Scenic program, use ``sampled(route_points)`` when selecting lanes randomly.
    Raises ``ValueError`` if the route has fewer than two points or its elevation is unavailable
    or ambiguous. Elevation comes from the nearest driving lane within 4 m and pi/8 radians
    of the route direction. Candidate lanes must agree in height within 1 m.
    """
    points: list[tuple[float, float]] = []
    for lane in lanes:
        joining = len(points) >= 2
        for point in lane.centerline.points:
            xy = float(point[0]), float(point[1])
            if points and math.dist(xy, points[-1]) <= 1e-6:
                continue
            if joining:
                preceding = np.subtract(points[-1], points[-2])
                ahead = np.subtract(xy, points[-1])
                if preceding @ ahead <= 0.:
                    continue
                joining = False
            points.append(xy)
    if len(points) < 2:
        raise ValueError("A Scenic route requires at least two distinct centerline points")
    xy_points = np.asarray(points)
    tangents = np.diff(xy_points, axis=0)
    directions = np.vstack((tangents[0], xy_points[2:] - xy_points[:-2], tangents[-1]))
    lengths = np.linalg.norm(directions, axis=1)
    if not (lengths > 0).all():
        raise ValueError("A Scenic route doubles back at a centerline point")
    directions /= lengths[:, None]
    elevation = _road_elevation(scenario_map)
    return tuple((x, y, elevation.at(xy, direction))
                 for (x, y), xy, direction in zip(points, xy_points, directions))


def _recipe_template(template: Path) -> tuple[float, int, Mapping[str, Any], str]:
    specification = yaml.safe_load(template.read_text(encoding="utf-8"))
    if not isinstance(specification, Mapping) or set(specification) != {
        "time_step", "decision_steps", "scenario",
    }:
        raise ValueError("Scenic templates require exactly time_step, decision_steps and scenario")
    scenario = specification["scenario"]
    if not isinstance(scenario, Mapping):
        raise ValueError("Scenic template scenario must be a mapping")
    forbidden = scenario.keys() & {"npcs", "lead", "ego_goal", "traffic_lights"}
    if forbidden:
        raise ValueError(f"Scenic template scenario cannot define {', '.join(sorted(forbidden))}")
    client = scenario.get("client")
    map_name = client.get("map_name") if isinstance(client, Mapping) else None
    if not isinstance(map_name, str) or not map_name or Path(map_name).name != map_name:
        raise ValueError("Scenic template requires a client.map_name matching a map filename stem")
    ego = scenario.get("ego")
    if not isinstance(ego, Mapping) or (ego.keys() & {"spawn", "spawn_transform"}):
        raise ValueError("Scenic template requires an ego mapping without spawn or spawn_transform")
    time_step, decision_steps = specification["time_step"], specification["decision_steps"]
    require_positive_number(time_step, "time_step")
    require_positive_integer(decision_steps, "decision_steps")
    return float(time_step), decision_steps, scenario, map_name


def _route_poses(
    route: Sequence[tuple[float, float, float]], speed_mps: float, xy: np.ndarray,
    time_step: float, decision_steps: int,
) -> tuple[tuple[ActorState, ...], dict[str, float]]:
    require_nonnegative_number(speed_mps, "speed_mps")
    points = np.asarray(route, dtype=float)
    if (points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 2
            or not np.isfinite(points).all()):
        raise ValueError("Scenic ego route requires at least two finite XYZ points")
    deltas = np.diff(points, axis=0)
    horizontal_lengths = np.linalg.norm(deltas[:, :2], axis=1)
    if not (horizontal_lengths > 0).all():
        raise ValueError("Scenic route segments require distinct horizontal endpoints")
    projection, index, _ = project_to_polyline(points[:, :2], xy)
    if np.linalg.norm(projection - xy) > _MAX_ROUTE_DISTANCE_M:
        raise ValueError("Scenic ego is more than 2 m from its route")
    lengths = np.linalg.norm(deltas, axis=1)
    arc_lengths = np.r_[0.0, np.cumsum(lengths)]
    fraction = np.linalg.norm(projection - points[index, :2]) / horizontal_lengths[index]
    start = float(arc_lengths[index] + fraction * lengths[index])
    remaining = float(arc_lengths[-1] - start)
    deceleration = _NOMINAL_DECELERATION_MPS2
    cruise_speed = min(speed_mps, math.sqrt(2 * deceleration * remaining))
    braking_distance = cruise_speed**2 / (2 * deceleration)
    cruise_duration = (max(0., remaining - braking_distance) / cruise_speed
                       if cruise_speed else 0.)
    headings = np.arctan2(deltas[:, 1], deltas[:, 0])
    pitches = -np.arctan2(deltas[:, 2], horizontal_lengths)
    tangents = deltas / lengths[:, None]
    states = []
    for step in range(decision_steps + 1):
        elapsed = step * time_step
        braking_time = min(max(0., elapsed - cruise_duration), cruise_speed / deceleration)
        speed = max(0., cruise_speed - deceleration * braking_time)
        distance = (cruise_speed * (min(elapsed, cruise_duration) + braking_time)
                    - .5 * deceleration * braking_time**2)
        progress = min(float(arc_lengths[-1]), start + distance)
        segment = min(len(lengths) - 1, int(np.searchsorted(arc_lengths, progress, side="right")) - 1)
        position = points[segment] + (progress - arc_lengths[segment]) * tangents[segment]
        rotation = rotation_matrix((0., math.degrees(pitches[segment]), math.degrees(headings[segment])))
        states.append(ActorState(make_pose(rotation, position), tuple(map(float, speed * tangents[segment]))))
    goal = {"x": float(points[-1, 0]), "y": float(points[-1, 1]),
            "yaw_deg": math.degrees(headings[-1])}
    return tuple(states), goal


def _spawn_at(x: float, y: float, z: float, yaw_rad: float) -> dict[str, Any]:
    return {"spawn": None, "spawn_transform": {
        "location": {"x": x, "y": -y, "z": z + _SPAWN_CLEARANCE_M},
        "rotation": {"pitch": 0., "yaw": -math.degrees(yaw_rad), "roll": 0.},
    }}


def _sample_recipe(
    scene: Any, scenario_map: ScenarioMap, template: Mapping[str, Any], time_step: float,
    decision_steps: int, metadata: Mapping[str, Any],
) -> CarlaRecipe:
    scenario = deepcopy(dict(template))
    ego = scene.egoObject
    if ego is None or not getattr(ego, "isVehicle", False):
        raise ValueError("A Scenic recipe requires a vehicle as ego")
    trajectory, scenario["ego_goal"] = _route_poses(
        ego.route, ego.speed, np.asarray((ego.position.x, ego.position.y)), time_step, decision_steps,
    )
    initial = trajectory[0].pose
    scenario["ego"].update(_spawn_at(
        *map(float, initial[:3, 3]), math.atan2(initial[1, 0], initial[0, 0]),
    ))
    motion: dict[str, PrescribedMotion | ScriptedDriving] = {
        "ego": PrescribedMotion(trajectory=trajectory),
    }
    npcs = []
    for obj in scene.objects:
        if obj is ego:
            continue
        if not getattr(obj, "isVehicle", False):
            raise ValueError("Scenic CARLA recipes support only vehicles")
        blueprint = obj.blueprint
        if not isinstance(blueprint, str) or not blueprint:
            raise ValueError("Scenic NPC blueprint must be a nonempty CARLA blueprint name")
        options = {name: getattr(obj, name) for name in (
            "maneuvers", "time_headway_s", "minimum_gap_m") if hasattr(obj, name)}
        driving = ScriptedDriving(route=obj.route, speed_mps=obj.speed, **options)
        x, y = float(obj.position.x), float(obj.position.y)
        yaw = float(obj.heading) + math.pi / 2
        elevation = _road_elevation(scenario_map).at(
            np.asarray((x, y)), np.asarray((math.cos(yaw), math.sin(yaw))),
        )
        motion[f"npc:{len(npcs)}"] = driving
        npcs.append({"type": "CarlaNpc", "npc_type": blueprint, **_spawn_at(x, y, elevation, yaw)})
    scenario["npcs"] = npcs
    if "traffic_lights" in scene.params:
        scenario["traffic_lights"] = scene.params["traffic_lights"]
    return CarlaRecipe(scenario, decision_steps, time_step, motion, metadata)


def generate_carla_recipes(
    programs: Sequence[Path], template: Path, map_directory: Path, count: int, seed: int,
) -> dict[str, CarlaRecipe]:
    """Compile and sample an equal number of recipes per program with independent seeds.

    The nominal ego cruises and brakes to a stop at 3 m/s². Native spawn poses sit 0.5 m
    above the mapped road surface to let the vehicles settle.
    """
    from scenic import scenarioFromFile
    from scenic.core.distributions import RejectionException

    require_positive_integer(count, "count")
    require_nonnegative_integer(seed, "seed")
    time_step, decision_steps, specification, map_name = _recipe_template(template)
    if len({program.stem for program in programs}) != len(programs):
        raise ValueError("Scenic program filenames must have distinct stems")
    xodr = map_directory.resolve() / f"{map_name}.xodr"
    map_bytes = xodr.read_bytes()
    scenario_map = read_opendrive(map_bytes.decode("utf-8"), name=map_name)
    if isinstance(scenario_map, Unavailable):
        raise ValueError(f"Cannot read Scenic map {map_name}: {scenario_map.reason}")
    recipes = {}
    sampling_errors = (TypeError, ValueError, AttributeError, RuntimeError, RejectionException)
    map_digest = sha256(map_bytes).hexdigest()
    scenic_version = version("scenic")
    for program in programs:
        random.seed(seed)
        np.random.seed(seed)
        compiled = scenarioFromFile(str(program), params={
            "map": str(xodr), "scenario_map": scenario_map, "duration_s": decision_steps * time_step,
        }, mode2D=True)
        program_digest = sha256(program.read_bytes()).hexdigest()
        for index in range(count):
            try:
                scene, _ = compiled.generate()
                metadata = {"scenic": {"program": program.name, "program_sha256": program_digest,
                                       "map_sha256": map_digest, "seed": seed, "index": index,
                                       "scenic_version": scenic_version}}
                recipes[f"{program.stem}-{index:03}"] = _sample_recipe(
                    scene, scenario_map, specification, time_step, decision_steps, metadata,
                )
            except sampling_errors as error:
                raise ValueError(f"{program.name}, sample {index}: {error}") from error
    return recipes


__all__ = ["sampled", "lane_orientation", "route_points", "extend_straight"]
