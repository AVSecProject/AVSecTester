"""Export the map polylines of Autoware's neural motion predictor. Runs in the Autoware image.

It runs Autoware's map loader and follows the ``LaneletConverter`` of ``autoware_simpl_prediction``
in Autoware 1.9.0. Each polyline has 20 evenly spaced points in map coordinates.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

_POINTS = 20
_LOADER_TIMEOUT_S = 60.
_MAP_TOPIC = "/map/vector_map"
_ROADWAYS = frozenset({"road", "highway", "road_shoulder", "bicycle_lane"})
_BOUNDARIES = frozenset({"line_thin", "line_thick", "road_border", "virtual"})


def resample(points: np.ndarray, count: int = _POINTS) -> np.ndarray:
    """Return ``count`` points at equal horizontal distances along a polyline."""
    points = np.asarray(points, dtype=float)[:, :2]
    if len(points) < 2:
        return points
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    arc = np.r_[0., np.cumsum(lengths)]
    targets = np.linspace(0., arc[-1], count)
    return np.stack([np.interp(targets, arc, points[:, axis]) for axis in (0, 1)], axis=1)


def _published_map(directory: Path):
    """Return the Lanelet2 map that Autoware's own loader publishes for a map directory.

    The order of its lanelets decides the direction of borders that two lanes share, so the map
    must come from the loader and not from a second parser.
    """
    from autoware_map_msgs.msg import LaneletMapBin
    import lanelet2
    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile

    launches = (
        ("autoware_map_projection_loader", "map_projection_loader.launch.xml",
         {"map_projector_info_path": directory / "map_projector_info.yaml",
          "lanelet2_map_path": directory / "lanelet2_map.osm"}),
        ("autoware_map_loader", "lanelet2_map_loader.launch.xml",
         {"lanelet2_map_path": directory / "lanelet2_map.osm",
          "lanelet2_map_topic": _MAP_TOPIC}),
    )
    messages: list = []
    rclpy.init()
    node = rclpy.create_node("avsectester_map_export")
    node.create_subscription(LaneletMapBin, _MAP_TOPIC, messages.append,
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    processes = [subprocess.Popen(
        ["ros2", "launch", package, launch, *(f"{key}:={value}" for key, value in options.items())],
        stdout=sys.stderr, start_new_session=True) for package, launch, options in launches]
    try:
        deadline = time.monotonic() + _LOADER_TIMEOUT_S
        while not messages:
            if time.monotonic() > deadline:
                raise TimeoutError("Autoware's map loader published no map")
            rclpy.spin_once(node, timeout_sec=.2)
    finally:
        for process in processes:
            os.killpg(process.pid, signal.SIGINT)
        rclpy.try_shutdown()
    with tempfile.NamedTemporaryFile(suffix=".bin") as serialized:
        serialized.write(bytes(messages[0].data))
        serialized.flush()
        projector = lanelet2.projection.UtmProjector(lanelet2.io.Origin(0., 0.))
        return lanelet2.io.load(serialized.name, projector)


def _polylines(lanelet_map) -> list[np.ndarray]:
    def tag(item, name: str) -> str | None:
        return item.attributes[name] if name in item.attributes else None

    def points(line) -> np.ndarray:
        return resample(np.array([(point.x, point.y) for point in line]))

    lines, taken = [], set()
    for lanelet in lanelet_map.laneletLayer:
        subtype = tag(lanelet, "subtype")
        if subtype in _ROADWAYS:
            lines.append(points(lanelet.centerline))
            for bound in (lanelet.leftBound, lanelet.rightBound):
                if bound.id not in taken:
                    lines.append(points(bound))
                    taken.add(bound.id)
        elif subtype == "crosswalk":
            lines.append(points(lanelet.polygon3d()))
    for line in lanelet_map.lineStringLayer:
        if tag(line, "type") in _BOUNDARIES and line.id not in taken:
            lines.append(points(line))
            taken.add(line.id)
    return lines


def main() -> None:
    """Write the polylines of one map as an ``(N, 20, 2)`` array."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path, help="Autoware map directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    lines = np.stack(_polylines(_published_map(args.map)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, lines)
    print(f"{len(lines)} polylines written to {args.output}")


if __name__ == "__main__":
    main()
