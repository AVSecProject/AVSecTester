"""openpilot behind AVSecTester's driving-system interface (``avsec run``).

``OpenpilotAVStack`` consumes the NuRec camera ``Observation`` and returns a rig-frame
``Control.trajectory``, so openpilot drives the standard closed loop (``NuRecSimulator`` +
``AlpaSimController``) like any other AVStack. It runs comma's real deployed vision + policy models
in-process as differentiable torch (``OpenpilotModel``); the same model object serves the white-box
lane attack. The scene ships one wide 120deg camera, which the model reprojects into openpilot's
road (fcam) and wide (ecam) inputs.

Reference it from a config by its import path::

    type: integrations.openpilot.avsec.stack:OpenpilotAVStack

This models the standard lane-keeping threat model (as in DRP, Sato et al. USENIX Sec 2021): the ego
holds its cruise speed (driver/ACC) while openpilot steers, and the attack targets steering. openpilot
has no speed input and infers motion from optical flow, so the stack (a) primes the model at reset
with the scene's real recent frames and (b) advances forward at the scene's cruise speed, steering by
openpilot's lateral plan resampled onto the cruise distances. This keeps strong flow cues (no cold
stall) and isolates the lateral effect the attack produces.

Coordinate frames: openpilot's device frame is x-forward, y-right, z-down; the framework's rig frame
is x-forward, y-left, z-up, so planned positions are mapped (x, -y, -z).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

from collections.abc import Mapping as _Mapping

from avsectester.closed_loop.avstacks.base import AVStack
from avsectester.closed_loop.timing import HistoryRequirement
from avsectester.data_types import Control, Observation, read_camera_rgb
from avsectester.validation import timestamp_to_microseconds

from .model import OpenpilotModel, T_IDXS, default_models_dir

_DEFAULT_MODELS = str(default_models_dir())


class OpenpilotAVStack(AVStack):
    """Real openpilot (vision + policy) as an end-to-end camera policy.

    ``models_dir`` holds the traced ``driving_vision.pt`` / ``driving_policy.pt`` (see
    ``trace_models.py``). ``camera_id`` is the scene camera reprojected into openpilot's cameras.
    ``pitch_deg`` is the mounting pitch that frames the road for the narrow camera. ``seed`` is the
    run seed (accepted for framework compatibility; openpilot inference is deterministic).
    """

    provides_detections = False
    decision_time_step: ClassVar[float | None] = 0.1         # match the NuRec dataset cadence

    _PRIME_FRAMES: ClassVar[int] = 10         # scene frames used to warm the temporal state at reset
    _DEFAULT_CRUISE_MPS: ClassVar[float] = 15.0

    @classmethod
    def required_history(cls, options: "_Mapping[str, Any]") -> HistoryRequirement:
        """Recorded camera frames the model needs at reset (must match the instance history)."""
        return HistoryRequirement(duration_us=cls._PRIME_FRAMES * 100_000, samples=cls._PRIME_FRAMES)

    def __init__(self, models_dir: str | Path = _DEFAULT_MODELS,
                 camera_id: str = "camera_front_wide_120fov", device: str = "cpu",
                 hfov_deg: float = 120.0, pitch_deg: float = -26.0, is_rhd: bool = False,
                 cruise_speed_mps: float | None = None, seed: int | None = None) -> None:
        self.models_dir = str(models_dir)
        self.camera_id = camera_id
        self.device = device
        self.hfov_deg, self.pitch_deg, self.is_rhd = float(hfov_deg), float(pitch_deg), bool(is_rhd)
        self.cruise_speed_mps = None if cruise_speed_mps is None else float(cruise_speed_mps)
        self.seed = seed
        # Deliver a short burst of recent recorded frames at reset to prime the flow-based model.
        self.history = self.required_history({})
        self._model: OpenpilotModel | None = None
        self._cruise: float = self._DEFAULT_CRUISE_MPS
        self._closed = False

    @property
    def command_modes(self) -> frozenset[str]:
        """The control modes this stack emits (openpilot returns a planned trajectory)."""
        return frozenset({"trajectory"})

    @property
    def models(self) -> Mapping[str, Any]:
        """The loaded vision and policy models, empty until the first reset loads them."""
        return {} if self._model is None else {"vision": self._model.vision, "policy": self._model.policy}

    def _load(self) -> None:
        self._model = OpenpilotModel(self.models_dir, device=self.device, hfov_deg=self.hfov_deg,
                                     pitch_deg=self.pitch_deg, is_rhd=self.is_rhd)

    def reset(self, observation: Observation) -> None:
        """Load (or reset) the model and prime its temporal state from the recorded recent frames."""
        if self._closed:
            raise RuntimeError("OpenpilotAVStack is closed")
        if observation.sensor_data.get(self.camera_id) is None:
            raise ValueError(f"openpilot observation is missing camera {self.camera_id!r}")
        import torch

        if self._model is None:
            self._load()
        else:
            self._model.reset()
        self._cruise = (self.cruise_speed_mps if self.cruise_speed_mps is not None
                        else max(float(observation.ego_speed or 0.0), 1.0)
                        if observation.ego_speed else self._DEFAULT_CRUISE_MPS)
        # Prime the flow-based model with the recorded recent frames (oldest -> newest).
        primer = [torch.as_tensor(sample.data, dtype=torch.float32, device=self.device)
                  for sample in observation.delivered(self.camera_id) if sample.data is not None]
        if primer:
            self._model.prime(primer[:-1])        # keep the newest frame for the first decision

    def close(self) -> None:
        """Release the loaded model; further decisions raise until the next reset."""
        self._closed = True
        self._model = None

    def __call__(self, observation: Observation) -> Control:
        """Run one openpilot decision and return its planned path as a rig-frame trajectory."""
        if self._closed or self._model is None:
            raise RuntimeError("Reset OpenpilotAVStack before requesting a decision")
        import torch

        _, rgb = read_camera_rgb(observation, self.camera_id)             # (H,W,3) uint8 RGB
        position = self._model.step(torch.as_tensor(rgb, dtype=torch.float32, device=self.device))
        self._last_lanes = self._model.last_lanes                          # (2,33,3) rig-frame ego lanes
        return Control(trajectory=self._to_waypoints(position, observation))

    def component_log(self):
        """Publish openpilot's detected ego-lane boundaries for the recorder/visualizer.

        Returns rig-frame polylines (x-forward, y-left, z-up) for the two ego-lane boundaries of
        the current decision, so ``avsec visualize`` can overlay what the model perceived. The
        planned path is already recorded as the decision's ``Control.trajectory``.
        """
        lanes = getattr(self, "_last_lanes", None)
        return None if lanes is None else {"lane_lines": lanes.tolist()}

    def _to_waypoints(self, position, observation: Observation) -> list:
        """Build a rig-frame trajectory: forward at cruise speed, lateral from openpilot's plan.

        openpilot's lateral offset ``y_op(x_op)`` (device frame, +y right) is resampled onto the
        cruise forward distances ``x = cruise * T_IDXS``, then mapped to the rig frame (+y left,
        z up). The rig t0 origin is prepended; heading comes from the path tangent. Times are the
        openpilot T_IDXS on the simulator clock.
        """
        import numpy as np

        pts = np.asarray(position, dtype=float)
        x_op, y_op = pts[:, 0], pts[:, 1]
        order = np.argsort(x_op)                                         # interp needs increasing x
        x_fwd = self._cruise * T_IDXS                                   # forced forward progression
        lateral_op = np.interp(x_fwd, x_op[order], y_op[order])
        rig = np.stack([x_fwd, -lateral_op, np.zeros_like(x_fwd)], axis=1)   # (x fwd, y left, z up)

        origin = timestamp_to_microseconds(observation.t)
        waypoints = [((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), origin)]
        for i in range(1, len(rig)):                                     # skip t0 (the origin)
            x, y, z = rig[i]
            px, py = rig[i - 1, 0], rig[i - 1, 1]
            yaw = math.atan2(y - py, x - px) if (x != px or y != py) else 0.0
            quat = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
            time_us = origin + round(float(T_IDXS[i]) * 1e6)
            waypoints.append(((float(x), float(y), float(z)), quat, time_us))
        return waypoints
