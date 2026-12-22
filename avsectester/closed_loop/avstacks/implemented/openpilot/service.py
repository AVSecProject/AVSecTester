"""Evaluate the attack on the REAL deployed openpilot, served by the Phase B bridge service.

``OpenpilotServiceAVStack`` is the black-box evaluation target of the openpilot transfer attack:
the patch is optimized on the in-process differentiable surrogate (:mod:`.stack`), then deployed
and measured here against the real prebuilt openpilot (engaged ``modeld`` + ``controlsd``) running
in a container behind ``scripts/preparation/openpilot/op_service.py``. The stack reprojects the
simulator camera into openpilot's road and wide cameras exactly like the surrogate, sends the raw
openpilot-sized frames to the service, and realizes the real model's planned path. It works for any
simulator that consumes a trajectory command (NuRec) and, in ``actuator`` mode, returns openpilot's
own steering/throttle/brake for CARLA.
"""
from __future__ import annotations

import math
import socket
import struct
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

from avsectester.closed_loop.avstacks.base import AVStack
from avsectester.closed_loop.timing import HistoryRequirement
from avsectester.data_types import Control, Observation
from avsectester.geometry import CameraCalibration
from avsectester.validation import timestamp_to_microseconds

from .camera import openpilot_grids, reproject
from .constants import T_IDXS
from .stack import camera_rgb

_CAMERA_W, _CAMERA_H = 1928, 1208
_FRAME_BYTES = _CAMERA_H * _CAMERA_W * 3
_PATH_FLOATS = 33 * 3
_LANE_FLOATS = 2 * 33 * 3
_RESPONSE_BYTES = 4 + (_PATH_FLOATS + _LANE_FLOATS + 3) * 4


class _ServiceClient:
    """Length-fixed TCP client to the openpilot bridge service (op_service.py)."""

    def __init__(self, host: str, port: int, timeout_s: float = 60.0) -> None:
        self._sock = socket.create_connection((host, port), timeout=timeout_s)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def infer(
        self, speed_mps: float, road: np.ndarray, wide: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._sock.sendall(struct.pack(">f", float(speed_mps)) + road.tobytes() + wide.tobytes())
        got = bytearray()
        while len(got) < _RESPONSE_BYTES:
            block = self._sock.recv(_RESPONSE_BYTES - len(got))
            if not block:
                raise ConnectionError("openpilot service closed the connection")
            got += block
        buffer = bytes(got)
        path = np.frombuffer(buffer, np.float32, _PATH_FLOATS, 4).reshape(33, 3).copy()
        lanes = np.frombuffer(
            buffer, np.float32, _LANE_FLOATS, 4 + _PATH_FLOATS * 4).reshape(2, 33, 3).copy()
        control = np.frombuffer(
            buffer, np.float32, 3, 4 + (_PATH_FLOATS + _LANE_FLOATS) * 4).copy()
        return path, lanes, control

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


class OpenpilotServiceAVStack(AVStack):
    """Drive from the real deployed openpilot served over TCP (black-box evaluation target).

    ``endpoint`` is ``host:port`` of a running ``op_service.py`` (start it with
    ``scripts/preparation/openpilot/op_service.py`` in the pinned openpilot container).
    ``control_mode`` selects the returned command: ``trajectory`` realizes the real model's planned
    path on a fixed cruise speed (lane-keeping threat model, for NuRec), while ``actuator`` returns
    openpilot's own steering/throttle/brake (for CARLA physics).
    """

    provides_detections = False
    decision_time_step: ClassVar[float | None] = 0.1
    _DEFAULT_CRUISE_MPS: ClassVar[float] = 15.0
    _MINIMUM_CRUISE_MPS: ClassVar[float] = 1.0

    @classmethod
    def required_history(cls, options: Mapping[str, Any]) -> HistoryRequirement:
        """Match the surrogate: five seconds of recorded frames warm the real model's buffer."""
        return HistoryRequirement(duration_us=5_000_000, samples=51)

    def __init__(
        self,
        endpoint: str = "127.0.0.1:5599",
        camera_id: str = "camera_front_wide_120fov",
        control_mode: str = "trajectory",
        cruise_speed_mps: float | None = None,
        reproject_device: str = "cuda",
        seed: int | None = None,
    ) -> None:
        if control_mode not in {"trajectory", "actuator"}:
            raise ValueError("control_mode must be 'trajectory' or 'actuator'")
        self._reproject_device = reproject_device
        host, _, port = endpoint.partition(":")
        if not host or not port.isdigit():
            raise ValueError("endpoint must be host:port")
        self._host, self._port = host, int(port)
        self.camera_id = camera_id
        self.control_mode = control_mode
        self.cruise_speed_mps = None if cruise_speed_mps is None else float(cruise_speed_mps)
        self.seed = seed
        self.history = self.required_history({})
        self._client: _ServiceClient | None = None
        self._grids: tuple[Any, Any] | None = None
        self._device = "cpu"
        self._cruise = self._DEFAULT_CRUISE_MPS
        self._ready = False
        self._closed = False
        self._decision_count = 0
        self._last_lanes: np.ndarray | None = None

    @property
    def command_modes(self) -> frozenset[str]:
        return frozenset({self.control_mode})

    def component_log(self) -> dict[str, Any] | None:
        """Publish the real model's ego lane detection so the visualizer can draw it.

        ``laneLines`` arrive in the device frame; drop the mount-relative height and draw the
        boundaries at road level, matching the in-process stack's ``ego_lane_polylines``.
        """
        if self._last_lanes is None:
            return None
        lanes = self._last_lanes.astype(float).copy()
        lanes[:, :, 2] = 0.0
        return {"lane_lines": lanes.tolist()}

    def _calibration(self, observation: Observation) -> CameraCalibration:
        calibration = observation.calibration.get(self.camera_id)
        if not isinstance(calibration, CameraCalibration):
            raise ValueError("openpilot requires calibrated camera observations")
        return calibration

    def _frames_bytes(self, src_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import torch

        assert self._grids is not None
        device = self._device
        source = torch.as_tensor(
            np.ascontiguousarray(src_rgb[:, :, :3]), dtype=torch.float32, device=device)
        road_grid, wide_grid = self._grids
        road = reproject(source, road_grid).clamp(0, 255).to(torch.uint8).cpu().numpy()
        wide = reproject(source, wide_grid).clamp(0, 255).to(torch.uint8).cpu().numpy()
        return np.ascontiguousarray(road), np.ascontiguousarray(wide)

    def reset(self, observation: Observation) -> None:
        """Connect to the service and warm the real model with the recorded history frames."""
        if self._closed:
            raise RuntimeError("OpenpilotServiceAVStack is closed")
        import torch

        calibration = self._calibration(observation)
        self._device = (self._reproject_device
                        if self._reproject_device.startswith("cuda") and torch.cuda.is_available()
                        else "cpu")
        self._grids = openpilot_grids(calibration, self._device)
        if self._client is None:
            self._client = _ServiceClient(self._host, self._port)
        speed = observation.ego_speed
        self._cruise = (self.cruise_speed_mps if self.cruise_speed_mps is not None
                        else max(float(speed), self._MINIMUM_CRUISE_MPS) if speed
                        else self._DEFAULT_CRUISE_MPS)
        # Feed the recorded history frames in time order to warm openpilot's temporal buffer.
        history = sorted(
            (sample.time_us, sample.data)
            for sample in observation.delivered(self.camera_id) if sample.data is not None
        )
        if not history:
            raise ValueError("openpilot reset requires recorded camera frames")
        for _, data in history:
            road, wide = self._frames_bytes(camera_rgb(data))
            self._client.infer(self._cruise, road, wide)
        self._ready = True
        self._decision_count = 0
        self._last_lanes = None

    def __call__(self, observation: Observation) -> Control:
        """Send the current frame to the real openpilot and return its command."""
        if self._closed or not self._ready or self._client is None:
            raise RuntimeError("Reset OpenpilotServiceAVStack before requesting a decision")
        samples = sorted(
            (sample.time_us, sample.data)
            for sample in observation.delivered(self.camera_id) if sample.data is not None
        )
        if not samples:
            raise ValueError("openpilot decision requires a delivered camera frame")
        road, wide = self._frames_bytes(camera_rgb(samples[-1][1]))
        path, lanes, control = self._client.infer(self._cruise, road, wide)
        self._last_lanes = lanes
        self._decision_count += 1
        import os as _os
        if _os.environ.get("OP_DEBUG"):
            import sys as _sys
            src = np.asarray(camera_rgb(samples[-1][1]))
            print(f"[OPDBG] dec={self._decision_count} "
                  f"srchash={hash(src.tobytes()) & 0xffffff:06x} "
                  f"roadhash={hash(road.tobytes()) & 0xffffff:06x} "
                  f"road_sum={int(road.astype('int64').sum())} "
                  f"path_y16={float(path[16, 1]):.4f} path_y32={float(path[32, 1]):.4f} "
                  f"ctrl={[round(float(c), 3) for c in control]}", file=_sys.stderr, flush=True)
        if self.control_mode == "actuator":
            steer, throttle, brake = (float(value) for value in control)
            return Control(throttle=throttle, brake=brake, steer=steer)
        return Control(trajectory=self._to_waypoints(path, observation))

    def _to_waypoints(self, position: np.ndarray, observation: Observation) -> list:
        """Map the real model's lateral plan onto a fixed cruise trajectory in rig coordinates."""
        pts = np.asarray(position, dtype=float)
        x_op, y_op = pts[:, 0], pts[:, 1]
        order = np.argsort(x_op)
        x_fwd = self._cruise * T_IDXS
        lateral_op = np.interp(x_fwd, x_op[order], y_op[order])
        rig = np.stack([x_fwd, -lateral_op, np.zeros_like(x_fwd)], axis=1)
        origin = timestamp_to_microseconds(observation.t)
        waypoints = [((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), origin)]
        for index in range(1, len(rig)):
            x, y, z = rig[index]
            px, py = rig[index - 1, :2]
            yaw = math.atan2(y - py, x - px) if (x != px or y != py) else 0.0
            quat = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
            time_us = origin + round(float(T_IDXS[index]) * 1e6)
            waypoints.append(((float(x), float(y), float(z)), quat, time_us))
        return waypoints

    def close(self) -> None:
        """Release the service connection."""
        self._closed = True
        self._ready = False
        if self._client is not None:
            self._client.close()
            self._client = None


__all__ = ["OpenpilotServiceAVStack"]
