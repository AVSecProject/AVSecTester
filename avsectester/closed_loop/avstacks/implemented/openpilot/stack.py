"""Openpilot lateral planning with a fixed cruise speed in the AVSecTester loop."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from avsectester.closed_loop.avstacks.base import AVStack
from avsectester.closed_loop.timing import HistoryRequirement
from avsectester.data_types import Control, Observation
from avsectester.geometry import CameraCalibration
from avsectester.validation import timestamp_to_microseconds

from .constants import CONTEXT_IMAGES, FEATURE_INTERVAL_US, HIDDEN_SLICE, T_IDXS


def camera_rgb(payload: Any) -> np.ndarray:
    """Return the HWC uint8 RGB pixels of one camera payload.

    Accepts image wrappers exposing ``rgb_image`` and raw arrays, in uint8 or 0-255 float (some
    simulators deliver float RGB), casting to uint8 as the framework's ``read_camera_rgb`` does.
    """
    image = getattr(payload, "rgb_image", None)
    if image is None and isinstance(payload, np.ndarray):
        image = payload
    pixels = np.asarray(image) if image is not None else np.empty(0)
    if pixels.ndim != 3 or pixels.shape[2] < 3:
        raise ValueError("openpilot requires HWC RGB camera acquisitions")
    return pixels[:, :, :3].astype(np.uint8)


def context_times(time_us: int) -> tuple[int, ...]:
    """Capture times of the 26 images one decision uses, oldest first, 0.2 seconds apart."""
    return tuple(time_us - FEATURE_INTERVAL_US * index for index in range(CONTEXT_IMAGES - 1, -1, -1))


class OpenpilotAVStack(AVStack):
    """Use openpilot's lateral path while maintaining a fixed cruise speed.

    ``models_dir`` contains prepared TorchScript vision and policy models. The environment
    variable ``AVSECTESTER_OPENPILOT_MODELS`` overrides ``models_dir``. The camera is selected
    from ``Observation`` with its calibrated lens and rig transform.
    The victim plans every 0.1 seconds. Like openpilot, each decision pairs the current image
    with the image 0.2 seconds earlier and adds the features of the 24 earlier pairs at
    0.2 second spacing. A feature depends only on its image pair, so each capture time
    computes it once. ``cruise_speed_mps`` sets the speed. Without it the stack keeps the
    speed at reset with a floor of 1 m/s, or 15 m/s when that speed is zero or unknown.
    """

    provides_detections = False
    decision_time_step: ClassVar[float | None] = 0.1
    _DEFAULT_CRUISE_MPS: ClassVar[float] = 15.0
    _MINIMUM_CRUISE_MPS: ClassVar[float] = 1.0

    @classmethod
    def required_history(cls, options: Mapping[str, Any]) -> HistoryRequirement:
        """Require five seconds of recorded camera frames for the first decisions."""
        return HistoryRequirement(duration_us=5_000_000, samples=51)

    def __init__(
        self,
        models_dir: Path | None = None,
        camera_id: str = "camera_front_wide_120fov",
        device: str = "cpu",
        is_rhd: bool = False,
        cruise_speed_mps: float | None = None,
        seed: int | None = None,
        model: Any = None,
    ) -> None:
        override = os.environ.get("AVSECTESTER_OPENPILOT_MODELS")
        self.models_dir = Path(override) if override else models_dir
        self.camera_id = camera_id
        self.device = device
        self.is_rhd = bool(is_rhd)
        self.cruise_speed_mps = None if cruise_speed_mps is None else float(cruise_speed_mps)
        self.seed = seed
        self.history = self.required_history({})
        self._model = model
        self._frames: dict[int, np.ndarray] = {}
        self._features: dict[int, Any] = {}
        self._ready = False
        self._selected_image_times: tuple[int, ...] = ()
        self._last_feature_history: np.ndarray | None = None
        self._last_lanes: np.ndarray | None = None
        self._decision_count = 0
        self._cruise = self._DEFAULT_CRUISE_MPS
        self._closed = False

    @property
    def command_modes(self) -> frozenset[str]:
        """The control modes this stack emits."""
        return frozenset({"trajectory"})

    @property
    def models(self) -> Mapping[str, Any]:
        """The loaded model, available after reset for a bound scorer."""
        if self._model is None:
            return {}
        return {"driver": self._model, "vision": self._model.vision, "policy": self._model.policy}

    def _load(self) -> None:
        from .model import OpenpilotModel

        if self.models_dir is None:
            raise ValueError("OpenpilotAVStack requires models_dir")
        self._model = OpenpilotModel(self.models_dir, device=self.device, is_rhd=self.is_rhd)

    def _calibration(self, observation: Observation) -> CameraCalibration:
        calibration = observation.calibration.get(self.camera_id)
        if not isinstance(calibration, CameraCalibration):
            raise ValueError("openpilot requires calibrated camera observations")
        return calibration

    def _tensor(self, time_us: int) -> Any:
        import torch

        if time_us not in self._frames:
            raise ValueError(f"openpilot is missing recorded camera frame at {time_us} us")
        return torch.as_tensor(self._frames[time_us], dtype=torch.float32, device=self.device)

    def _new_frames(self, observation: Observation) -> None:
        self._frames.update({
            sample.time_us: camera_rgb(sample.data)
            for sample in observation.delivered(self.camera_id)
            if sample.data is not None
        })

    def _feature(self, time_us: int, calibration: CameraCalibration) -> Any:
        """Return the hidden state of the image pair ending at ``time_us``."""
        import torch

        feature = self._features.get(time_us)
        if feature is None:
            assert self._model is not None
            with torch.no_grad():
                output = self._model.paired_vision(
                    self._tensor(time_us - FEATURE_INTERVAL_US), self._tensor(time_us), calibration,
                )
            feature = output[HIDDEN_SLICE]
            self._features[time_us] = feature
        return feature

    def _discard_before(self, time_us: int) -> None:
        """Keep the frames and features that a decision at or after ``time_us`` can use."""
        oldest = context_times(time_us)[0]
        self._frames = {time: image for time, image in self._frames.items() if time >= oldest}
        self._features = {time: value for time, value in self._features.items() if time > oldest}

    def reset(self, observation: Observation) -> None:
        """Compute the first decision's feature history from recorded frames."""
        if self._closed:
            raise RuntimeError("OpenpilotAVStack is closed")
        calibration = self._calibration(observation)
        if self._model is None:
            self._load()
        assert self._model is not None
        self._model.reset()
        self._ready = False
        self._frames.clear()
        self._features.clear()
        self._new_frames(observation)
        if not self._frames:
            raise ValueError("openpilot reset requires recorded camera frames")
        times = context_times(max(self._frames))
        missing = [time for time in times if time not in self._frames]
        if missing:
            raise ValueError(f"openpilot reset is missing {len(missing)} historical camera frames")
        for time_us in times[1:-1]:
            self._feature(time_us, calibration)
        self._ready = True
        self._selected_image_times = ()
        self._last_feature_history = None
        self._last_lanes = None
        self._decision_count = 0
        speed = observation.ego_speed
        self._cruise = (self.cruise_speed_mps if self.cruise_speed_mps is not None
                        else max(float(speed), self._MINIMUM_CRUISE_MPS) if speed
                        else self._DEFAULT_CRUISE_MPS)

    def ingest(self, observation: Observation) -> None:
        """Keep camera frames delivered while recorded motion bypasses policy decisions."""
        if self._closed or not self._ready:
            raise RuntimeError("Reset OpenpilotAVStack before ingesting observations")
        self._new_frames(observation)
        self._discard_before(max(self._frames))

    def __call__(self, observation: Observation) -> Control:
        """Plan a lateral path from the current image pair and the earlier features."""
        import torch

        from .model import ego_lane_polylines

        if self._closed or self._model is None or not self._ready:
            raise RuntimeError("Reset OpenpilotAVStack before requesting a decision")
        calibration = self._calibration(observation)
        self._new_frames(observation)
        time_us = max(self._frames)
        times = context_times(time_us)
        with torch.no_grad():
            history = [self._feature(time, calibration) for time in times[1:-1]]
            output = self._model.paired_vision(
                self._tensor(times[-2]), self._tensor(time_us), calibration,
            )
            hidden = output[HIDDEN_SLICE]
            self._features[time_us] = hidden
            position = self._model.plan_from_hidden(hidden, history).cpu().numpy()
        self._selected_image_times = times
        self._last_feature_history = torch.stack(history).cpu().numpy().copy()
        self._last_lanes = ego_lane_polylines(output)
        self._decision_count += 1
        self._discard_before(time_us)
        return Control(trajectory=self._to_waypoints(position, observation))

    def component_log(self) -> dict[str, Any] | None:
        """Record selected image times, feature history and perceived lane boundaries."""
        if self._decision_count == 0:
            return None
        record: dict[str, Any] = {
            "selected_image_times_us": self._selected_image_times,
            "feature_history": self._last_feature_history,
            "decision_index": self._decision_count - 1,
        }
        if self._last_lanes is not None:
            record["lane_lines"] = self._last_lanes.tolist()
        return record

    def close(self) -> None:
        """Release the loaded model and temporal state."""
        self._closed = True
        self._ready = False
        self._model = None
        self._frames.clear()
        self._features.clear()

    def _to_waypoints(self, position: np.ndarray, observation: Observation) -> list:
        """Map lateral planning onto a fixed cruise trajectory in rig coordinates."""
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


__all__ = ['OpenpilotAVStack', 'camera_rgb', 'context_times']
