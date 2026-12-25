"""A `SimulatorBridge` whose world is `ExternalWorld` (frames/speed injected from outside).

Reuses openpilot's `SimulatorBridge` unchanged: it starts `SimulatedCar` (CAN/panda) and
`SimulatedSensors` (IMU/GPS/camera) threads and the actuator read-back loop exactly as the
MetaDrive bridge does; only the `World` is ours. `get_world()` exposes the live world so a caller
can push frames / read back `last_controls`.
"""
from __future__ import annotations

from multiprocessing import Queue

try:
    from openpilot.tools.sim.bridge.common import SimulatorBridge
except ModuleNotFoundError:  # bare env (CLI --help/discovery); real use runs in the openpilot container
    SimulatorBridge = object

from .external_world import ExternalWorld


class ExternalBridge(SimulatorBridge):
    TICKS_PER_FRAME = 5

    def __init__(self, dual_camera: bool = True, high_quality: bool = False, speed_mps: float = 10.0) -> None:
        super().__init__(dual_camera, high_quality)
        self._speed_mps = speed_mps
        self._world: ExternalWorld | None = None

    def spawn_world(self, q: Queue) -> ExternalWorld:
        self._world = ExternalWorld(dual_camera=self.dual_camera, speed_mps=self._speed_mps)
        return self._world

    def get_world(self) -> ExternalWorld | None:
        return self._world


if __name__ == "__main__":  # importable library; this only exposes --help for the scripts check
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
