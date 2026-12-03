"""Step A of the scenario pipeline: sample a Scenic scene into a scene-config file.

Runs in the isolated Scenic environment (conda env ``avsec-scenic``; see
docs/development/scenic.md). It is general: it compiles any ``.scenic`` program against a
CARLA-exported OpenDRIVE map, samples one or more scenes, and writes a small JSON "scene
config" per scene --- the sampled scene parameters plus the ego start pose. It does not touch
the target geometry or build a recipe; that is Step B (``materialize.py``), which runs in the
AVSecTester environment and reads these files.

The boundary between the two steps is this JSON file, so Scenic stays fully isolated from
the attacks, the framework core and the runtime.

Usage (in the avsec-scenic env):
    python scripts/scenario/sample_scene.py configs/scenario/stop_sign_approach.scenic \
        --map tests/core/maps/fixtures/straight_stop.xodr \
        --count 3 --seed 0 --out /tmp/scenes
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scenic


def _jsonable(value):
    """Reduce Scenic/NumPy scalar types to plain JSON values; keep structure otherwise."""
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return str(value)


def _ego_pose(scene):
    """Ego start position (x, y, z) and heading (rad) in the map frame."""
    ego = scene.egoObject
    position = ego.position
    return {
        "position": [float(position.x), float(position.y), float(position.z)],
        "heading_rad": float(ego.heading),
    }


def sample(scenic_path: Path, map_path: Path, count: int, seed: int):
    """Compile and sample ``count`` scenes, returning a list of scene-config dicts."""
    scenario = scenic.scenarioFromFile(
        str(scenic_path), params={"map": str(map_path)}, mode2D=True,
    )
    internal = {"map", "map_options", "use2DMap"}   # Scenic/model-internal params, not scenario config
    scenes = []
    for index in range(count):
        scene, _ = scenario.generate(maxIterations=2000)
        params = {name: _jsonable(value) for name, value in scene.params.items()
                  if name not in internal}
        scenes.append({
            "scenic_file": str(scenic_path),
            "map": str(map_path),
            "seed": seed + index,
            "index": index,
            "params": params,
            "ego_start": _ego_pose(scene),
        })
    return scenes


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample a Scenic scene into scene-config JSON.")
    parser.add_argument("scenic_file", type=Path)
    parser.add_argument("--map", type=Path, required=True, help="CARLA-exported OpenDRIVE (.xodr)")
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True, help="Output directory for scene JSON")
    args = parser.parse_args()

    import random
    random.seed(args.seed)

    scenes = sample(args.scenic_file, args.map, args.count, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.scenic_file.stem
    written = []
    for scene in scenes:
        path = args.out / f"{stem}_{scene['index']:03d}.json"
        path.write_text(json.dumps(scene, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        written.append(path)
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
