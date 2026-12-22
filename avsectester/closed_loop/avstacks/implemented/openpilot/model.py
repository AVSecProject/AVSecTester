"""Run openpilot vision and policy TorchScript modules on calibrated camera frames."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from avsectester.geometry import CameraCalibration

from . import camera, preprocess
from .constants import HISTORY_LEN, PLAN_IDX_N, PLAN_SLICE, PLAN_WIDTH, X_IDXS


_LANE_LINES = slice(117, 645)
_EGO_LANES = (1, 2)

# Inverse camera warps from openpilot prebuilt 90a9ef277c3253d8f2ffe77ffb824231411a8dda.
# They use the level camera orientation used by the virtual road and wide views.
_WARP_MAIN = ((2.909890175, 0., 219.068130493), (0., 2.909890175, 465.489227295), (0., 0., 1.))
_WARP_EXTRA = ((1.246153831, 0., 644.984619141), (0., 1.246153831, 414.833831787), (0., 0., 1.))


def ego_lane_lateral(vision_out: torch.Tensor) -> torch.Tensor:
    """Return the ego lane centre lateral offset (33,) in rig metres, keeping gradients.

    The vision output carries the predicted lane-line lateral at each longitudinal
    anchor directly (no policy). Averaging the two ego boundaries gives the perceived
    lane centre, the output a lane-shift attack moves. Positive is rig-left, matching
    ``ego_lane_polylines``.
    """
    lanes = vision_out[_LANE_LINES][:264].reshape(4, 33, 2)
    return -lanes[list(_EGO_LANES), :, 0].mean(0)


def ego_lane_polylines(vision_out: torch.Tensor) -> np.ndarray:
    """Return ego lane boundaries in rig coordinates at road height.

    Model lane height is relative to the camera mount. The visualizer draws
    these boundaries at road height while retaining the predicted lateral
    offsets at the model's longitudinal anchors.
    """
    lanes = vision_out[_LANE_LINES][:264].reshape(4, 33, 2).detach().cpu().numpy()
    out = np.zeros((len(_EGO_LANES), PLAN_IDX_N, 3))
    for k, lane in enumerate(_EGO_LANES):
        out[k, :, 0] = X_IDXS
        out[k, :, 1] = -lanes[lane, :, 0]
        out[k, :, 2] = 0.0
    return out


class OpenpilotModel:
    """Openpilot vision and policy modules fed by calibrated virtual camera images."""

    def __init__(self, models_dir: str | Path | None, *, device: str = "cpu",
                 is_rhd: bool = False, vision: Any = None, policy: Any = None) -> None:
        self.device = device
        if vision is None or policy is None:
            if models_dir is None:
                raise ValueError("openpilot requires models_dir or injected vision and policy modules")
            root = Path(models_dir)
            vision = torch.jit.load(str(root / "driving_vision.pt"), map_location=device)
            policy = torch.jit.load(str(root / "driving_policy.pt"), map_location=device)
        self.vision = vision.eval()
        self.policy = policy.eval()
        self.warp_main = torch.tensor(_WARP_MAIN, dtype=torch.float32, device=device)
        self.warp_extra = torch.tensor(_WARP_EXTRA, dtype=torch.float32, device=device)
        self.traffic = torch.tensor([[0.0, 1.0] if is_rhd else [1.0, 0.0]], device=device)
        self._grid_calibration: Any = None
        self._grids: tuple[torch.Tensor, ...] | None = None

    def reset(self) -> None:
        """Drop the cached camera sampling grids between scenes."""
        self._grid_calibration = None
        self._grids = None

    def openpilot_frames(self, nurec_rgb: torch.Tensor, calibration: CameraCalibration,
                         ) -> tuple[torch.Tensor, ...]:
        """Map calibrated NuRec RGB into level road and wide virtual cameras."""
        if self._grid_calibration is not calibration or self._grids is None:
            self._grids = camera.openpilot_grids(calibration, self.device)
            self._grid_calibration = calibration
        return tuple(camera.reproject(nurec_rgb, grid) for grid in self._grids)

    def vision_outputs(self, road_rgb: torch.Tensor, wide_rgb: torch.Tensor,
                       prev_road: torch.Tensor, prev_wide: torch.Tensor) -> torch.Tensor:
        """Run the vision model on paired openpilot camera frames."""
        img = preprocess.rgb_to_model_input(road_rgb, self.warp_main, prev_road)
        big = preprocess.rgb_to_model_input(wide_rgb, self.warp_extra, prev_wide)
        return self.vision(img, big)[0]

    def paired_vision(self, previous: torch.Tensor, current: torch.Tensor,
                      calibration: CameraCalibration) -> torch.Tensor:
        """Run vision on an image and the image captured 0.2 seconds before it."""
        previous_road, previous_wide = self.openpilot_frames(previous, calibration)
        road, wide = self.openpilot_frames(current, calibration)
        return self.vision_outputs(road, wide, previous_road, previous_wide)

    def plan_from_hidden(self, hidden: torch.Tensor,
                         feature_history: list[torch.Tensor]) -> torch.Tensor:
        """Return 33 planned positions from a hidden state and 24 earlier features."""
        if len(feature_history) != HISTORY_LEN - 1:
            raise ValueError("openpilot policy requires 24 recorded historical features")
        feats = torch.stack([*feature_history, hidden], dim=0).unsqueeze(0)
        desire = torch.zeros(1, HISTORY_LEN, 8, device=hidden.device)
        plan = self.policy(desire, self.traffic, feats)[0, PLAN_SLICE]
        mean = plan[: PLAN_IDX_N * PLAN_WIDTH].reshape(PLAN_IDX_N, PLAN_WIDTH)
        return mean[:, 0:3]


__all__ = ['OpenpilotModel', 'ego_lane_lateral', 'ego_lane_polylines']
