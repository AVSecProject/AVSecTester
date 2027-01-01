"""Film saved CARLA runs again with a better camera for the homepage videos.

Recorded camera images are small, because a large camera would slow down a real-time drive. This
tool places the vehicles of a run at their saved poses, tick by tick, and saves the images of a
presentation camera at the decisions that have a recorded image. No driving system runs, and the
motion is the saved one. Run it from the repository root in the ``carla-experiment`` service, with
an idle CARLA server:

    python -m scripts.website.replay_carla OUTPUT --dataset DATASET --segment 0 \\
        --treatments clean spoofing --camera autoware-camera-0 --images IMAGES

``make_media compare --images IMAGES`` then uses these images.
"""
from __future__ import annotations

import argparse
import queue
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from avsectester.closed_loop.simulators.implemented.carla.conversions import carla_transform
from avsectester.evaluation.visualization import camera_view
from avsectester.runlog import RunLog
from scripts.website.make_media import image_path, read_run

WARM_UP_TICKS = 60
"""Ticks at the first pose, in which exposure, lighting and textures settle."""
TIMEOUT_S = 60.0


def scenario_of(dataset: Path, log: RunLog) -> dict[str, Any]:
    """Return the CARLA scenario of a run from its dataset configuration."""
    recipes = yaml.safe_load(dataset.read_text(encoding="utf-8"))["options"]["recipes"]
    return recipes[log.metadata["segment"]["scenario_id"]]["options"]["scenario"]


def film(world: Any, log: RunLog, scenario: dict[str, Any], arguments: argparse.Namespace,
         treatment: str) -> int:
    """Replay one run and save its images. Return their number."""
    import carla

    blueprints = world.get_blueprint_library()
    models = {"ego": scenario["ego"]["vehicle"],
              **{f"npc:{index}": npc["npc_type"] for index, npc in enumerate(scenario.get("npcs") or ())}}
    last = len(log.steps) if arguments.last_step is None else arguments.last_step + 1
    steps = log.steps[:last]

    def states(index: int) -> dict[str, Any]:
        snapshot = steps[index].physical_pre
        return {"ego": snapshot.ego, **snapshot.actors}

    actors: dict[str, Any] = {}
    camera = None
    try:
        for name, state in states(0).items():
            actor = world.spawn_actor(blueprints.find(models[name]), carla_transform(state.pose))
            actors[name] = actor
            actor.set_simulate_physics(False)
        blueprint = blueprints.find("sensor.camera.rgb")
        for key, value in (("image_size_x", arguments.size[0]), ("image_size_y", arguments.size[1]),
                           ("fov", arguments.fov)):
            blueprint.set_attribute(key, str(value))
        x, y, z, pitch = arguments.camera_pose
        camera = world.spawn_actor(
            blueprint, carla.Transform(carla.Location(x, y, z), carla.Rotation(pitch=pitch)),
            attach_to=actors["ego"])
        images: queue.Queue[Any] = queue.Queue()
        camera.listen(images.put)

        def tick(index: int) -> Any:
            for name, state in states(index).items():
                actors[name].set_transform(carla_transform(state.pose))
            for identity, color in steps[index].physical_pre.traffic_lights.items():
                light = lights.get(identity)
                if light is not None and color != "unknown" and shown.get(identity) != color:
                    light.set_state(getattr(carla.TrafficLightState, color.capitalize()))
                    shown[identity] = color
            frame = world.tick()
            while True:
                image = images.get(timeout=TIMEOUT_S)
                if image.frame >= frame:
                    return image

        lights = {str(actor.get_opendrive_id()): actor for actor in world.get_actors()
                  if actor.type_id == "traffic.traffic_light"}
        shown: dict[str, str] = {}
        world.freeze_all_traffic_lights(True)
        for _ in range(WARM_UP_TICKS):
            tick(0)
        count = 0
        for index, record in enumerate(steps):
            image = tick(index)
            if camera_view(record, arguments.camera) is None:
                continue
            path = image_path(arguments.images, arguments.segment, arguments.seed, treatment, record.step)
            path.parent.mkdir(parents=True, exist_ok=True)
            save(image, path)
            count += 1
        return count
    finally:
        world.freeze_all_traffic_lights(False)
        if camera is not None:
            camera.stop()
            camera.destroy()
        for actor in actors.values():
            actor.destroy()
        world.tick()


def save(image: Any, path: Path) -> None:
    from PIL import Image

    pixels = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
    Image.fromarray(pixels[:, :, 2::-1]).save(path, quality=95, subsampling=0)


def main() -> None:
    import carla

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output", type=Path, help="Experiment output directory (runs.output)")
    parser.add_argument("--dataset", type=Path, required=True, help="Dataset configuration of the runs")
    parser.add_argument("--segment", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--treatments", nargs="+", required=True)
    parser.add_argument("--camera", required=True, help="Recorded camera that selects the decisions")
    parser.add_argument("--images", type=Path, required=True, help="Directory for the images")
    parser.add_argument("--size", type=int, nargs=2, default=(1920, 1080), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--fov", type=float, default=90.0)
    parser.add_argument("--camera-pose", type=float, nargs=4, default=(1.5, 0.0, 1.5, 0.0),
                        metavar=("X", "Y", "Z", "PITCH"),
                        help="Camera pose on the ego, in CARLA's axes, in meters and degrees")
    parser.add_argument("--last-step", type=int)
    parser.add_argument("--port", type=int, default=2000)
    arguments = parser.parse_args()

    client = carla.Client("127.0.0.1", arguments.port)
    client.set_timeout(TIMEOUT_S)
    logs = {name: read_run(arguments.output, arguments.segment, name, arguments.seed)
            for name in arguments.treatments}
    for name, log in logs.items():
        scenario = scenario_of(arguments.dataset, log)
        world = client.load_world(scenario["client"]["map_name"])
        original = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = log.steps[1].physical_pre.t - log.steps[0].physical_pre.t
        world.apply_settings(settings)
        try:
            count = film(world, log, scenario, arguments, name)
        finally:
            world.apply_settings(original)
        print(f"{name}: {count} images in {arguments.images}")


if __name__ == "__main__":
    main()
