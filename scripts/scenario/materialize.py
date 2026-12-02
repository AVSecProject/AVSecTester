"""Step B of scenario materialization: a Scenic scene config -> CARLA recipe + run configs.

Runs in the CARLA experiment container (it needs both the ``carla`` client and
``avsectester``). It uses CARLA's native lane API to place the ego on a stop-sign approach
lane in a built town, so no manual world<->native coordinate conversion is needed, and it
emits a ``CarlaDataset`` component config plus a run config that feeds the existing
stop-sign patch pipeline. The stop sign itself is resolved from the map by the attack
(``read_opendrive`` already returns face-center pose + extent for this town), so nothing
here touches the attack.

The CARLA stop-sign landmark id equals the ``read_opendrive`` control id, so the approach
chosen here and the sign the attack selects are the same object.

Usage (inside the container):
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


def _load_scene(path: Path | None) -> dict:
    """Read a Step A scene-config file, or return built-in defaults when none is given."""
    if path is None:
        return {"params": {"approach_m": 45.0, "hold_steps": 20, "patch_width_m": 0}}
    return json.loads(path.read_text())


def _approach_waypoint(carla_map, landmark, approach_m: float):
    """The lane waypoint ``approach_m`` before a stop sign, and the sign's controlled lane.

    The landmark sits beside the road; projecting its location to the nearest driving lane
    gives the controlled lane, and walking back along that lane gives the approach start.
    """
    import carla

    stop_wp = carla_map.get_waypoint(
        landmark.transform.location, project_to_road=True, lane_type=carla.LaneType.Driving)
    back = stop_wp.previous(approach_m)
    if not back:
        return None
    return back[0], stop_wp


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


def build_recipe(scene: dict, map_name: str, carla_map, *, sign_id: int | None,
                 camera_id: str, image_size: tuple[int, int], time_step: float) -> tuple[dict, int]:
    """Choose a stop-sign approach and build one ``CarlaRecipe`` option mapping."""
    import carla

    params = scene.get("params", {})
    approach_m = float(params.get("approach_m", 45.0))
    hold_steps = int(params.get("hold_steps", 20))

    landmarks = carla_map.get_all_landmarks_of_type("206")
    if not landmarks:
        raise SystemExit("The town has no stop-sign (type 206) landmarks")
    chosen = None
    for landmark in landmarks:
        if sign_id is not None and int(landmark.id) != sign_id:
            continue
        result = _approach_waypoint(carla_map, landmark, approach_m)
        if result is not None:
            chosen = (landmark, *result)
            break
    if chosen is None:
        raise SystemExit(f"No stop-sign approach found (sign_id={sign_id}, approach_m={approach_m})")
    landmark, approach_wp, stop_wp = chosen

    ahead = stop_wp.next(15.0)
    goal_wp = ahead[0] if ahead else stop_wp

    # One decision per tick; cover the approach at a conservative cruise plus the hold and
    # acceleration from a standstill, so the planner reaches and stops at the sign.
    cruise_mps = 6.0
    seconds = approach_m / cruise_mps + 8.0
    decision_steps = int(math.ceil(seconds / time_step)) + hold_steps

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
                    "spawn_transform": _transform_dict(approach_wp.transform),
                    "vehicle": "vehicle.lincoln.mkz",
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
                    "options": {"constant_control": {
                        "type": "avsectester.data_types:Control", "options": {"brake": 1.0}}},
                },
            },
            "metadata": {"stop_sign_landmark_id": int(landmark.id), "approach_m": approach_m},
        },
    }
    return recipe, int(landmark.id)


def main() -> None:
    parser = argparse.ArgumentParser(description="Materialize a Scenic scene into CARLA configs.")
    parser.add_argument("--scene", type=Path, default=None, help="Step A scene-config JSON")
    parser.add_argument("--map-name", default="Town10HD_Opt")
    parser.add_argument("--town-xodr", type=Path, default=Path("data/carla_maps/Town10HD_Opt.xodr"))
    parser.add_argument("--sign-id", type=int, default=None, help="Stop-sign landmark id; else first viable")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--camera-id", default="camera_front_wide_120fov")
    parser.add_argument("--image-size", type=int, nargs=2, default=(1280, 720))
    parser.add_argument("--time-step", type=float, default=0.05)
    parser.add_argument("--scenario-id", default="scenic_stop_sign_town10")
    parser.add_argument("--out-dataset", type=Path,
                        default=Path("configs/dataset/scenic_stop_sign_town10.yaml"))
    args = parser.parse_args()

    import carla

    client = carla.Client(args.host, args.port)
    client.set_timeout(120.0)
    world = client.get_world()
    if world.get_map().name.rsplit("/", 1)[-1] != args.map_name:
        world = client.load_world(args.map_name)
    carla_map = world.get_map()

    scene = _load_scene(args.scene)
    recipe, landmark_id = build_recipe(
        scene, args.map_name, carla_map, sign_id=args.sign_id, camera_id=args.camera_id,
        image_size=tuple(args.image_size), time_step=args.time_step)

    dataset = {
        "type": "CarlaDataset",
        "options": {
            "recipes": {args.scenario_id: recipe},
            "map_directory": "../../data/carla_maps",
        },
    }
    header = ("# Generated by scripts/scenario/materialize.py from a Scenic scene.\n"
              f"# Stop-sign approach on {args.map_name}, landmark id {landmark_id}.\n")
    args.out_dataset.parent.mkdir(parents=True, exist_ok=True)
    args.out_dataset.write_text(header + yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")
    print(f"wrote {args.out_dataset} (sign landmark {landmark_id}, "
          f"decision_steps {recipe['options']['decision_steps']})")


if __name__ == "__main__":
    main()
