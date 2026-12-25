"""A `World` whose frames and ego speed come from outside openpilot's own simulators.

It implements the exact `openpilot.tools.sim.lib.common.World` contract that
`SimulatedSensors.send_camera_images` and `bridge.common.SimulatorBridge._run` call, so no
openpilot code is modified. `set_frame()` / `set_speed()` are the injection points — in Phase A
a static synthetic frame is used; later they are fed from AVSecTester's rendered cameras.

The frame is a plain numpy array shared between the bridge loop and the camera thread because
both run in the same bridge process (unlike MetaDrive, which renders in a child process and needs
a multiprocessing shared array).
"""
from __future__ import annotations

import os

import numpy as np

try:
    from openpilot.tools.sim.lib.common import World, SimulatorState, vec3, W, H
except ModuleNotFoundError:  # bare env (CLI --help/discovery); real use runs in the openpilot container
    World = object
    SimulatorState = vec3 = None
    W = H = 0


class ExternalWorld(World):
    def __init__(self, dual_camera: bool = True, speed_mps: float = 10.0) -> None:
        super().__init__(dual_camera)
        self._speed_mps = float(speed_mps)
        self.last_controls = (0.0, 0.0, 0.0)  # (steer_deg, throttle, brake) read back from openpilot
        # `spawn_world` runs in the bridge child process, so a caller in the parent injects a frame
        # by pointing AVSEC_OP_FRAME (and optionally AVSEC_OP_WIDE_FRAME) at an (H,W,3) uint8 .npy.
        road = self._frame_from_env("AVSEC_OP_FRAME")
        wide = self._frame_from_env("AVSEC_OP_WIDE_FRAME")
        if road is None:
            self.set_frame(self._default_frame())
        else:
            self.set_frame(road, wide)

    @staticmethod
    def _frame_from_env(var: str) -> np.ndarray | None:
        path = os.environ.get(var)
        if not path:
            return None
        arr = np.load(path)
        return arr.astype(np.uint8)

    @staticmethod
    def _default_frame() -> np.ndarray:
        """A non-flat synthetic RGB frame (horizontal gradient) at openpilot's camera size."""
        column = np.linspace(0, 255, W, dtype=np.uint8)
        return np.repeat(np.repeat(column[None, :, None], H, axis=0), 3, axis=2)

    # ---- external injection points ----
    def set_frame(self, rgb: np.ndarray, wide_rgb: np.ndarray | None = None) -> None:
        assert rgb.shape == (H, W, 3) and rgb.dtype == np.uint8, f"road frame must be ({H},{W},3) uint8, got {rgb.shape}/{rgb.dtype}"
        self.road_image[:] = rgb
        wide = rgb if wide_rgb is None else wide_rgb
        assert wide.shape == (H, W, 3) and wide.dtype == np.uint8
        self.wide_road_image[:] = wide

    def set_speed(self, speed_mps: float) -> None:
        self._speed_mps = float(speed_mps)

    # ---- World contract ----
    def apply_controls(self, steer_angle: float, throttle_out: float, brake_out: float) -> None:
        self.last_controls = (float(steer_angle), float(throttle_out), float(brake_out))

    def tick(self) -> None:
        pass

    def read_state(self) -> None:
        pass

    def read_sensors(self, state: SimulatorState) -> None:
        state.velocity = vec3(self._speed_mps, 0.0, 0.0)
        state.bearing = 0.0
        state.steering_angle = 0.0
        state.valid = True

    def read_cameras(self) -> None:
        # One frame is ready: let the (20 Hz) camera thread consume exactly one.
        self.image_lock.release()

    def close(self, reason: str) -> None:
        pass

    def reset(self) -> None:
        pass


if __name__ == "__main__":  # importable library; this only exposes --help for the scripts check
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
