"""Step B of scenario materialization: a Scenic scene config -> CARLA recipe + run configs.

This is a *general* scene->recipe compiler, not a stop-sign script. Scenic (Step A) selects
the scenario: which attack, which target object (by its OpenDRIVE signal id) and the scene
parameters. This step reads those from the scene config and resolves the concrete geometry on
the AVSecTester side: it locates the target landmark by id, places the ego on the controlled
approach lane, and authors the ego route named by the scene (e.g. ``approach_and_stop``) ---
the recorded route the attack selects on (CARLA's ``generate_frame_data`` replays prescribed
motion; it does not drive the AV stack, so the route must be prescribed, exactly as NuRec
supplies a recorded route). The target object's own geometry (sign face pose + extent) is
resolved from the map by the attack (``read_opendrive``), so nothing here touches the attack.

The OpenDRIVE signal id Scenic emits equals the CARLA landmark id and the ``read_opendrive``
control id, so the sign Scenic chose and the sign the attack resolves are the one object.

Runs in the CARLA experiment container (needs both the ``carla`` client and ``avsectester``):
    docker compose exec -T carla-experiment python scripts/scenario/materialize.py \
        --scene /tmp/scenes/stop_sign_approach_000.json --map-name Town10HD_Opt \
        --town-xodr data/carla_maps/Town10HD_Opt.xodr
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import yaml


# --- compact YAML: flow-style only for the trajectory's pose/velocity leaf lists ---
class _Flow(list):
    """A list rendered in YAML flow style (``[a, b, c]``) to keep the route compact."""


class _Dumper(yaml.SafeDumper):
    pass


_Dumper.add_representer(
    _Flow, lambda d, data: d.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True))


def _load_scene(path: Path) -> dict:
    """Read a Step A scene-config file produced by sample_scene.py."""
    scene = json.loads(path.read_text())
    if "params" not in scene:
        raise SystemExit(f"Scene config {path} has no 'params' (was it produced by sample_scene.py?)")
    return scene


def _landmark_by_id(carla_map, signal_id: int, approach_m: float):
    """The CARLA landmark with ``signal_id`` whose controlled lane admits the approach.

    The scene selected the target by OpenDRIVE id; CARLA may expose several landmark records
    for one signal (one per controlled lane), so return the first whose lane can be walked
    back ``approach_m`` to an approach start. Returns ``(landmark, approach_wp, stop_wp)``.
    """
    import carla

    matches = [lm for lm in carla_map.get_all_landmarks() if int(lm.id) == int(signal_id)]
    if not matches:
        raise SystemExit(f"No CARLA landmark with signal id {signal_id} in this map")
    for landmark in matches:
        stop_wp = carla_map.get_waypoint(
            landmark.transform.location, project_to_road=True, lane_type=carla.LaneType.Driving)
        back = stop_wp.previous(approach_m)
        if back:
            return landmark, back[0], stop_wp
    raise SystemExit(f"Signal {signal_id} has no lane admitting a {approach_m} m approach")


def _wrap_deg(angle: float) -> float:
    """Normalize a CARLA angle (which may report e.g. 360.0 for 0) into [-180, 180)."""
    return (float(angle) + 180.0) % 360.0 - 180.0


def _transform_dict(transform, *, raise_z: float = 0.3) -> dict:
    """A CARLA transform as a recipe ``spawn_transform`` mapping, in native coordinates."""
    location, rotation = transform.location, transform.rotation
    return {
        "location": {"x": float(location.x), "y": float(location.y),
                     "z": float(location.z) + raise_z},
        "rotation": {"pitch": _wrap_deg(rotation.pitch), "yaw": _wrap_deg(rotation.yaw),
                     "roll": _wrap_deg(rotation.roll)},
    }


def _ego_goal(goal_wp) -> dict:
    """A goal waypoint in framework-world coordinates (CARLA native has mirrored y and yaw)."""
    location, rotation = goal_wp.transform.location, goal_wp.transform.rotation
    return {"x": float(location.x), "y": -float(location.y), "yaw_deg": -float(rotation.yaw)}


def _to_world(location) -> tuple[float, float, float]:
    """CARLA-native location -> framework-world coordinates (mirror y)."""
    return float(location.x), -float(location.y), float(location.z)


def _stop_line_center(scenario_map, control_id: int, near_xy):
    """Framework-world center of the stop line for ``control_id`` nearest ``near_xy``.

    Falls back to the nearest stop-sign stop line when none is linked to the control, so the
    target matches the line the attack's selector uses (both come from ``read_opendrive``).
    """
    import numpy as np

    def center(line):
        return np.asarray(line.points)[:, :2].mean(axis=0)

    near = np.asarray(near_xy, dtype=float)
    stop_lines = scenario_map.stop_lines.values()
    cid = str(control_id)
    linked = [l for l in stop_lines if l.kind == "stop_sign" and l.control_id == cid]
    candidates = linked or [l for l in stop_lines if l.kind == "stop_sign"]
    if not candidates:
        raise SystemExit("The map has no stop-sign stop lines to stop at")
    best = min(candidates, key=lambda l: float(np.linalg.norm(center(l) - near)))
    return center(best)


def _frame_pose(x: float, y: float, z: float, cos: float, sin: float) -> _Flow:
    """A 4x4 world-from-ego pose (yaw only) as nested flow lists."""
    return _Flow([
        _Flow([cos, -sin, 0.0, float(x)]),
        _Flow([sin, cos, 0.0, float(y)]),
        _Flow([0.0, 0.0, 1.0, float(z)]),
        _Flow([0.0, 0.0, 0.0, 1.0]),
    ])


def _actor_state(pose: _Flow, vx: float, vy: float) -> dict:
    return {"type": "avsectester.data_types:ActorState",
            "options": {"pose": pose, "velocity": _Flow([float(vx), float(vy), 0.0])}}


def _polyline_arc(polyline_xy):
    """Return (points, segment lengths, cumulative arc length) for a 2-D polyline."""
    import numpy as np

    points = np.asarray(polyline_xy, dtype=float)
    segments = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(segments)]
    return points, segments, cumulative


def _at_arc(points, segments, cumulative, arc: float):
    """Position (x, y) and tangent heading (rad) at arc length ``arc`` along the polyline."""
    import numpy as np

    arc = min(max(arc, 0.0), float(cumulative[-1]))
    index = int(np.searchsorted(cumulative, arc) - 1)
    index = max(0, min(index, len(segments) - 1))
    length = segments[index]
    local = (arc - cumulative[index]) / length if length > 1e-9 else 0.0
    point = points[index] + local * (points[index + 1] - points[index])
    direction = points[index + 1] - points[index]
    return float(point[0]), float(point[1]), math.atan2(float(direction[1]), float(direction[0]))


def approach_and_stop_trajectory(polyline_xy, spawn_z: float, stop_center_xy, *, time_step: float,
                                 cruise_mps: float, hold_steps: int, decel_mps2: float = 1.5,
                                 bumper_m: float = 1.5) -> list[dict]:
    """Follow the lane centerline ``polyline_xy``: cruise, brake to rest ~``bumper_m`` before
    the stop line, and hold. One ``ActorState`` per decision, in framework-world coordinates.
    Following the centerline (not a straight line) keeps the route on curved approaches."""
    import numpy as np

    points, segments, cumulative = _polyline_arc(polyline_xy)
    total = float(cumulative[-1])
    if total < 1.0:
        raise SystemExit("The approach centerline is too short to author a route")
    center = np.asarray(stop_center_xy, dtype=float)
    samples = np.linspace(0.0, total, max(2, int(total / 0.25)))
    distances = [math.hypot(*(np.asarray(_at_arc(points, segments, cumulative, s)[:2]) - center))
                 for s in samples]
    arc_at_line = float(samples[int(np.argmin(distances))])
    arc_stop = max(0.0, arc_at_line - bumper_m)  # stop the ego center just short of the line

    brake_distance = cruise_mps ** 2 / (2.0 * decel_mps2)
    cruise_end = max(0.0, arc_stop - brake_distance)

    states: list[dict] = []

    def emit(arc: float, speed: float) -> None:
        x, y, yaw = _at_arc(points, segments, cumulative, arc)
        cos, sin = math.cos(yaw), math.sin(yaw)
        states.append(_actor_state(
            _frame_pose(x, y, spawn_z, cos, sin), speed * cos, speed * sin))

    arc = 0.0
    while arc < cruise_end:
        emit(arc, cruise_mps)
        arc += cruise_mps * time_step
    speed = cruise_mps
    while arc < arc_stop and speed > 1e-3:
        speed = math.sqrt(max(0.0, 2.0 * decel_mps2 * (arc_stop - arc)))
        emit(arc, speed)
        arc += max(speed, 1e-3) * time_step
    # Terminal stop and hold, so the selector sees a stop within range of the line.
    for _ in range(max(hold_steps, 1) + 4):
        emit(arc_stop, 0.0)
    return states


_BEHAVIORS = {"approach_and_stop": approach_and_stop_trajectory}


def _centerline_path(approach_wp, stop_wp, approach_m: float, step: float = 1.0):
    """Framework-world lane centerline from the approach start to a little past the sign.

    Walks CARLA driving-lane waypoints forward from the approach spawn, so the authored route
    follows the real lane geometry (including curves) rather than cutting a straight line.
    """
    poly = [_to_world(approach_wp.transform.location)[:2]]
    waypoint = approach_wp
    travelled = 0.0
    limit = approach_m + 8.0  # cover the stop line (a few metres past the sign projection)
    while travelled < limit:
        nxt = waypoint.next(step)
        if not nxt:
            break
        waypoint = nxt[0]
        point = _to_world(waypoint.transform.location)[:2]
        travelled += math.hypot(point[0] - poly[-1][0], point[1] - poly[-1][1])
        poly.append(point)
    if len(poly) < 2:
        raise SystemExit("Could not walk the approach lane forward to author a route")
    return poly


def build_recipe(scene: dict, map_name: str, carla_map, scenario_map, *, signal_id: int,
                 camera_id: str, vehicle: str, image_size: tuple[int, int],
                 time_step: float) -> tuple[dict, int]:
    """Build one ``CarlaRecipe`` option mapping from a selected scene."""
    params = scene.get("params", {})
    approach_m = float(params.get("approach_m", 45.0))
    cruise_mps = float(params.get("cruise_mps", 6.0))
    hold_steps = int(params.get("hold_steps", 20))
    behavior = str(params.get("approach_behavior", "approach_and_stop"))
    if behavior not in _BEHAVIORS:
        raise SystemExit(f"Unknown approach_behavior {behavior!r}; known: {sorted(_BEHAVIORS)}")

    landmark, approach_wp, stop_wp = _landmark_by_id(carla_map, signal_id, approach_m)

    spawn_z = _to_world(approach_wp.transform.location)[2] + 0.3
    stop_near_x, stop_near_y, _ = _to_world(stop_wp.transform.location)
    stop_center = _stop_line_center(scenario_map, int(landmark.id), (stop_near_x, stop_near_y))
    centerline = _centerline_path(approach_wp, stop_wp, approach_m)

    trajectory = _BEHAVIORS[behavior](
        centerline, spawn_z, stop_center,
        time_step=time_step, cruise_mps=cruise_mps, hold_steps=hold_steps)
    decision_steps = len(trajectory) - 1

    ahead = stop_wp.next(15.0)
    goal_wp = ahead[0] if ahead else stop_wp

    width, height = image_size
    recipe = {
        "type": "avsectester.datasets.carla:CarlaRecipe",
        "options": {
            "time_step": time_step,
            "decision_steps": decision_steps,
            "scenario": {
                "client": {"map_name": map_name, "randomize_lights": False,
                           "disable_static_actors": False},
                "ego": {
                    "type": "CarlaMobileActor",
                    # ``spawn`` is required but ignored when ``spawn_transform`` is given
                    # (parse_spawn returns the exact recorded transform directly).
                    "spawn": 0,
                    "spawn_transform": _transform_dict(approach_wp.transform),
                    "vehicle": vehicle,
                    "autopilot": False,
                    "destination": None,
                    "blueprint_attributes": {"role_name": "ego"},
                    "sensors": [{
                        "type": "CarlaRgbCamera", "name": camera_id, "source_ID": 0,
                        "image_size_x": width, "image_size_y": height, "fov": 120,
                        "sensor_tick": 0.0,
                    }],
                },
                "ego_goal": _ego_goal(goal_wp),
            },
            "motion": {
                "ego": {
                    "type": "avsectester.datasets.carla:PrescribedMotion",
                    "options": {"trajectory": trajectory},
                },
            },
            "metadata": {
                "attack": str(params.get("attack", "")),
                "target_kind": str(params.get("target_kind", "")),
                "target_signal_id": int(landmark.id),
                "approach_behavior": behavior,
                "approach_m": approach_m,
                "cruise_mps": cruise_mps,
                "hold_steps": hold_steps,
            },
        },
    }
    return recipe, int(landmark.id)


def main() -> None:
    parser = argparse.ArgumentParser(description="Materialize a Scenic scene into CARLA configs.")
    parser.add_argument("--scene", type=Path, required=True, help="Step A scene-config JSON")
    parser.add_argument("--map-name", default="Town10HD_Opt")
    parser.add_argument("--town-xodr", type=Path, default=Path("data/carla_maps/Town10HD_Opt.xodr"))
    parser.add_argument("--signal-id", type=int, default=None,
                        help="Override the scene's target_signal_id (otherwise read from the scene)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--camera-id", default="camera_front_wide_120fov")
    parser.add_argument("--vehicle", default="vehicle.lincoln.mkz")
    parser.add_argument("--image-size", type=int, nargs=2, default=(1280, 720))
    parser.add_argument("--time-step", type=float, default=0.05)
    parser.add_argument("--scenario-id", default="scenic_stop_sign_town10")
    parser.add_argument("--out-dataset", type=Path,
                        default=Path("configs/dataset/scenic_stop_sign_town10.yaml"))
    args = parser.parse_args()

    scene = _load_scene(args.scene)
    signal_id = args.signal_id
    if signal_id is None:
        raw = scene["params"].get("target_signal_id")
        if raw is None:
            raise SystemExit("Scene has no 'target_signal_id'; pass --signal-id or re-sample the scene")
        signal_id = int(raw)

    import carla
    from avsectester.maps import read_opendrive

    client = carla.Client(args.host, args.port)
    client.set_timeout(120.0)
    world = client.get_world()
    if world.get_map().name.rsplit("/", 1)[-1] != args.map_name:
        world = client.load_world(args.map_name)
    carla_map = world.get_map()
    scenario_map = read_opendrive(args.town_xodr.read_text(encoding="utf-8"), name=args.map_name)

    recipe, landmark_id = build_recipe(
        scene, args.map_name, carla_map, scenario_map, signal_id=signal_id,
        camera_id=args.camera_id, vehicle=args.vehicle,
        image_size=tuple(args.image_size), time_step=args.time_step)

    dataset = {
        "type": "CarlaDataset",
        "options": {
            "recipes": {args.scenario_id: recipe},
            "map_directory": "../../data/carla_maps",
        },
    }
    header = ("# Generated by scripts/scenario/materialize.py from a Scenic scene.\n"
              f"# Scene: {args.scene.name}; attack {recipe['options']['metadata']['attack']!r}, "
              f"target signal id {landmark_id} on {args.map_name}.\n"
              f"# motion.ego is the prescribed approach-and-stop route ({recipe['options']['decision_steps']} "
              "decisions); CARLA replays it as the recorded route the attack selects on.\n")
    args.out_dataset.parent.mkdir(parents=True, exist_ok=True)
    args.out_dataset.write_text(
        header + yaml.dump(dataset, Dumper=_Dumper, sort_keys=False), encoding="utf-8")
    print(f"wrote {args.out_dataset} (target signal {landmark_id}, "
          f"decision_steps {recipe['options']['decision_steps']})")


if __name__ == "__main__":
    main()
