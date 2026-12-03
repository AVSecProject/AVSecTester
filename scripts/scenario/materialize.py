"""Step B of the scenario pipeline: a Scenic scene config -> a CARLA dataset recipe.

General across scenarios and does not need a live CARLA server. It reads a scene produced by
``sample_scene.py`` --- pure geometry (the ego pose and the approached ``stop_line_point``) ---
and compiles it into a ``CarlaDataset`` recipe:

  * the ego spawns at the scene's approach pose (``ego_start``), converted to CARLA's native frame;
  * the target object is resolved from the map (``read_opendrive``, an offline OpenDRIVE parse)
    as the control whose stop line is nearest the scene's ``stop_line_point`` --- its id is the
    one the attack resolves from the map (CARLA landmark id == ``read_opendrive`` control id);
  * the ego reference route is authored by ``--approach-behavior`` (``approach_and_stop`` drives
    from the spawn to the stop line and brakes to rest just short of it), with ``--cruise-mps`` /
    ``--hold-steps``. These route parameters and ``--target-kind`` belong to this step, not to
    Scenic. CARLA's ``generate_frame_data`` replays this prescribed route (it does not drive the
    AV stack), so the route is the recorded route the attack selects on --- the CARLA analogue of
    NuRec's recorded route.

Nothing here is specific to stop signs beyond the chosen behavior and target kind; the attack
never imports Scenic.

Usage (in the AVSecTester env; no CARLA server required):
    python scripts/scenario/materialize.py --scene scenes/stop_sign_approach_000.json \
        --map-name Town10HD_Opt --town-xodr data/carla_maps/Town10HD_Opt.xodr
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
    scene = json.loads(path.read_text())
    for key in ("params", "ego_start"):
        if key not in scene:
            raise SystemExit(f"Scene {path} lacks {key!r} (was it produced by sample_scene.py?)")
    return scene


def _resolve_target(scenario_map, stop_line_point, kind: str):
    """The control of ``kind`` whose stop line is nearest ``stop_line_point`` (framework-world).

    Returns ``(control_id, stop_line_center_xy)``. Scenic pins the approached stop line by point;
    the map gives the control id the attack will use.
    """
    import numpy as np

    target = np.asarray(stop_line_point, dtype=float)[:2]
    lines = [l for l in scenario_map.stop_lines.values() if l.kind == kind]
    if not lines:
        raise SystemExit(f"The map has no {kind} stop lines")

    def center(line):
        return np.asarray(line.points)[:, :2].mean(axis=0)

    line = min(lines, key=lambda l: float(np.linalg.norm(center(l) - target)))
    return line.control_id, center(line)


def _native_spawn(x: float, y: float, heading_rad: float, *, raise_z: float = 0.3) -> dict:
    """A framework-world approach pose as a CARLA-native ``spawn_transform`` (mirror y, map yaw).

    Scenic heading is measured counter-clockwise from +y; the framework->native y-mirror turns
    the facing vector ``(-sin h, cos h)`` into ``(-sin h, -cos h)``, whose CARLA yaw follows.
    """
    yaw_deg = math.degrees(math.atan2(-math.cos(heading_rad), -math.sin(heading_rad)))
    return {"location": {"x": float(x), "y": -float(y), "z": raise_z},
            "rotation": {"pitch": 0.0, "yaw": yaw_deg, "roll": 0.0}}


def _frame_pose(x: float, y: float, z: float, cos: float, sin: float) -> _Flow:
    """A 4x4 world-from-ego pose (yaw only) as nested flow lists."""
    return _Flow([_Flow([cos, -sin, 0.0, float(x)]), _Flow([sin, cos, 0.0, float(y)]),
                  _Flow([0.0, 0.0, 1.0, float(z)]), _Flow([0.0, 0.0, 0.0, 1.0])])


def _actor_state(pose: _Flow, vx: float, vy: float) -> dict:
    return {"type": "avsectester.data_types:ActorState",
            "options": {"pose": pose, "velocity": _Flow([float(vx), float(vy), 0.0])}}


def approach_and_stop_trajectory(start_xy, stop_xy, z: float, *, time_step: float,
                                 cruise_mps: float, hold_steps: int, decel_mps2: float = 1.5,
                                 bumper_m: float = 1.5) -> list[dict]:
    """Cruise from ``start_xy`` toward ``stop_xy`` and brake to rest ~``bumper_m`` before it,
    then hold. One ``ActorState`` per decision, in framework-world coordinates."""
    import numpy as np

    start = np.asarray(start_xy, dtype=float)
    heading = np.asarray(stop_xy, dtype=float) - start
    span = float(np.linalg.norm(heading))
    if span < bumper_m + 1.0:
        raise SystemExit("The approach is too short to author a route")
    unit = heading / span
    distance = span - bumper_m
    yaw = math.atan2(float(unit[1]), float(unit[0]))
    cos, sin = math.cos(yaw), math.sin(yaw)
    brake = cruise_mps ** 2 / (2.0 * decel_mps2)
    cruise_end = max(0.0, distance - brake)

    states: list[dict] = []

    def emit(arc: float, speed: float) -> None:
        p = start + min(arc, distance) * unit
        states.append(_actor_state(_frame_pose(p[0], p[1], z, cos, sin), speed * cos, speed * sin))

    arc, speed = 0.0, cruise_mps
    while arc < cruise_end:
        emit(arc, cruise_mps)
        arc += cruise_mps * time_step
    while arc < distance and speed > 1e-3:
        speed = math.sqrt(max(0.0, 2.0 * decel_mps2 * (distance - arc)))
        emit(arc, speed)
        arc += max(speed, 1e-3) * time_step
    for _ in range(max(hold_steps, 1) + 4):   # terminal stop + hold, so the selector sees a stop
        emit(distance, 0.0)
    return states


_BEHAVIORS = {"approach_and_stop": approach_and_stop_trajectory}


def build_recipe(scene: dict, scenario_map, map_name: str, *, camera_id: str, vehicle: str,
                 image_size: tuple[int, int], time_step: float, target_kind: str, behavior: str,
                 cruise_mps: float, hold_steps: int) -> tuple[dict, str]:
    """Compile a scene (ego pose + approached stop line) into one ``CarlaRecipe`` mapping.

    The scene carries only geometry; the reference-route parameters (behavior, cruise, hold) and
    the target kind come from this step, not from Scenic --- Scenic describes the scene, not the
    attack or its reference route.
    """
    ego = scene["ego_start"]
    if behavior not in _BEHAVIORS:
        raise SystemExit(f"Unknown approach_behavior {behavior!r}; known: {sorted(_BEHAVIORS)}")

    control_id, stop_center = _resolve_target(
        scenario_map, scene["params"]["stop_line_point"], target_kind)

    ego_x, ego_y = float(ego["position"][0]), float(ego["position"][1])
    spawn_z = float(ego["position"][2]) + 0.3
    spawn_transform = _native_spawn(ego_x, ego_y, float(ego["heading_rad"]))
    trajectory = _BEHAVIORS[behavior](
        (ego_x, ego_y), (float(stop_center[0]), float(stop_center[1])), spawn_z,
        time_step=time_step, cruise_mps=cruise_mps, hold_steps=hold_steps)

    width, height = image_size
    recipe = {
        "type": "avsectester.datasets.carla:CarlaRecipe",
        "options": {
            "time_step": time_step,
            "decision_steps": len(trajectory) - 1,
            "scenario": {
                "client": {"map_name": map_name, "randomize_lights": False,
                           "disable_static_actors": False},
                "ego": {
                    "type": "CarlaMobileActor",
                    "spawn": 0,   # required but ignored when spawn_transform is given
                    "spawn_transform": spawn_transform,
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
                "ego_goal": {"x": float(stop_center[0]), "y": float(stop_center[1]), "yaw_deg": 0.0},
            },
            "motion": {
                "ego": {"type": "avsectester.datasets.carla:PrescribedMotion",
                        "options": {"trajectory": trajectory}},
            },
            "metadata": {   # provenance only; the attack resolves the sign from the map itself
                "target_kind": target_kind,
                "target_signal_id": str(control_id),
                "approach_behavior": behavior,
                "cruise_mps": cruise_mps,
                "hold_steps": hold_steps,
            },
        },
    }
    return recipe, str(control_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile a Scenic scene into a CARLA dataset recipe.")
    parser.add_argument("--scene", type=Path, required=True, help="Scene-config JSON from sample_scene.py")
    parser.add_argument("--map-name", default="Town10HD_Opt")
    parser.add_argument("--town-xodr", type=Path, default=Path("data/carla_maps/Town10HD_Opt.xodr"))
    parser.add_argument("--camera-id", default="camera_front_wide_120fov")
    parser.add_argument("--vehicle", default="vehicle.lincoln.mkz")
    parser.add_argument("--image-size", type=int, nargs=2, default=(1280, 720))
    parser.add_argument("--time-step", type=float, default=0.05)
    # Reference-route parameters (how the clean ego drives the scene); not Scenic's concern.
    parser.add_argument("--target-kind", default="stop_sign")
    parser.add_argument("--approach-behavior", default="approach_and_stop")
    parser.add_argument("--cruise-mps", type=float, default=6.0)
    parser.add_argument("--hold-steps", type=int, default=20)
    parser.add_argument("--scenario-id", default="scenic_stop_sign_town10")
    parser.add_argument("--out-dataset", type=Path,
                        default=Path("configs/dataset/scenic_stop_sign_town10.yaml"))
    args = parser.parse_args()

    from avsectester.maps import read_opendrive

    scene = _load_scene(args.scene)
    scenario_map = read_opendrive(args.town_xodr.read_text(encoding="utf-8"), name=args.map_name)
    recipe, control_id = build_recipe(
        scene, scenario_map, args.map_name, camera_id=args.camera_id, vehicle=args.vehicle,
        image_size=tuple(args.image_size), time_step=args.time_step, target_kind=args.target_kind,
        behavior=args.approach_behavior, cruise_mps=args.cruise_mps, hold_steps=args.hold_steps)

    dataset = {"type": "CarlaDataset",
               "options": {"recipes": {args.scenario_id: recipe},
                           "map_directory": "../../data/carla_maps"}}
    header = ("# Generated by scripts/scenario/materialize.py from a Scenic scene.\n"
              f"# Scene: {args.scene.name}; {args.target_kind} target signal id {control_id} "
              f"on {args.map_name}.\n"
              f"# motion.ego is the prescribed approach-and-stop route "
              f"({recipe['options']['decision_steps']} decisions); CARLA replays it as the "
              "recorded route the attack selects on.\n")
    args.out_dataset.parent.mkdir(parents=True, exist_ok=True)
    args.out_dataset.write_text(
        header + yaml.dump(dataset, Dumper=_Dumper, sort_keys=False), encoding="utf-8")
    print(f"wrote {args.out_dataset} (target signal {control_id}, "
          f"decision_steps {recipe['options']['decision_steps']})")


if __name__ == "__main__":
    main()
