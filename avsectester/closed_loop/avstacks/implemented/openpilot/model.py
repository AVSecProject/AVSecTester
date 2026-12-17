"""The real openpilot driving model, run in-process as differentiable torch.

Loads the TorchScript `.pt` traced from openpilot's shipped `driving_vision.onnx` +
`driving_policy.onnx` (see `trace_models.py`) -- comma's real deployed weights, verified to match
the deployed tinygrad model to ~1e-6. One decision:

    NuRec wide 120deg RGB --reproject--> openpilot road(fcam) + wide(ecam)
        --warp/preprocess--> vision input (1,12,128,256) x2
        --vision--> outputs[1576]; hidden_state[1064:1576] -> 25-frame features_buffer
        --policy(desire, traffic_convention, features_buffer)--> plan[0:990]
        -> plan mean position (33,3) = the planned path.

`vision_outputs`/`plan_positions` keep gradients (used by the white-box attack). This module holds
only model state (the rolling feature buffer and previous frame); the AVStack wraps it.
"""
from __future__ import annotations

import os
from collections import deque
from pathlib import Path

import numpy as np
import torch

from . import camera, preprocess


def default_models_dir() -> Path:
    """Shared git-ignored home for the traced openpilot models (``models/openpilot``).

    Overridable with ``AVSECTESTER_OPENPILOT_MODELS``. Mirrors the alpamayo checkpoint
    convention so every driving system resolves its weights under the repo ``models/`` tree.
    """
    env = os.environ.get("AVSECTESTER_OPENPILOT_MODELS")
    if env:
        return Path(env)
    # <root>/avsectester/closed_loop/avstacks/implemented/openpilot/model.py -> parents[5] = root
    return Path(__file__).resolve().parents[5] / "models" / "openpilot"


FEATURE_LEN = 512         # hidden_state length (driving_vision outputs[1064:1576])
HISTORY_LEN = 25          # policy features_buffer depth
HIDDEN_SLICE = slice(1064, 1576)
PLAN_SLICE = slice(0, 990)
PLAN_IDX_N, PLAN_WIDTH = 33, 15        # 33 trajectory points x 15 dims, mean then std
# openpilot time indices: T_IDXS[i] = 10 * (i/32)^2 seconds.
T_IDXS = np.array([10.0 * (i / 32.0) ** 2 for i in range(PLAN_IDX_N)], dtype=np.float64)
# openpilot lane-line longitudinal anchors: X_IDXS[i] = 192 * (i/32)^2 metres ahead.
X_IDXS = np.array([192.0 * (i / 32.0) ** 2 for i in range(PLAN_IDX_N)], dtype=np.float64)
# driving_vision lane_lines: first 264 of this slice -> (4 lanes, 33 pts, 2=[y,z]); ego lanes 1,2.
_LANE_LINES = slice(117, 645)
_EGO_LANES = (1, 2)


def ego_lane_polylines(vision_out: torch.Tensor) -> np.ndarray:
    """Ego-lane boundaries as rig-frame polylines (2 lanes, 33, 3 = x-fwd, y-left, z-up).

    The model emits each lane point as (lateral, height) in the camera/device frame -- its height is
    camera-relative (~+1.3 m, the mount height, at the car) and is NOT the rig-up height. Feeding it as
    rig z lifts the near lane to eye level and smears it along the horizon. The lane boundaries lie on
    the road, the same plane the planned path is drawn on, so we draw them at road level (z=0, as the
    trajectory does) and keep only the (reliable) lateral at the fixed X_IDXS forward anchors.
    """
    lanes = vision_out[_LANE_LINES][:264].reshape(4, 33, 2).detach().cpu().numpy()
    out = np.zeros((len(_EGO_LANES), PLAN_IDX_N, 3))
    for k, lane in enumerate(_EGO_LANES):
        out[k, :, 0] = X_IDXS                 # longitudinal (forward)
        out[k, :, 1] = -lanes[lane, :, 0]     # device +y right -> rig +y left
        out[k, :, 2] = 0.0                     # road plane (the camera-relative height is not rig-up)
    return out


class OpenpilotModel:
    """Stateful in-process openpilot driver (vision + policy)."""

    def __init__(self, models_dir: str | Path, *, device: str = "cpu",
                 hfov_deg: float = 120.0, pitch_deg: float = -26.0, is_rhd: bool = False) -> None:
        models_dir = Path(models_dir)
        self.device = device
        self.vision = torch.jit.load(str(models_dir / "driving_vision.pt"), map_location=device).eval()
        self.policy = torch.jit.load(str(models_dir / "driving_policy.pt"), map_location=device).eval()
        _assets = Path(__file__).resolve().parent     # camera-calib warps ship beside this module
        self.warp_main = torch.as_tensor(np.load(_assets / "warp_main.npy"),
                                         dtype=torch.float32, device=device)
        self.warp_extra = torch.as_tensor(np.load(_assets / "warp_extra.npy"),
                                          dtype=torch.float32, device=device)
        self.hfov_deg, self.pitch_deg = hfov_deg, pitch_deg
        self.traffic = torch.tensor([[0.0, 1.0] if is_rhd else [1.0, 0.0]], device=device)
        self.reset()

    def reset(self) -> None:
        """Clear the policy feature history and the previous-frame buffers between runs."""
        self._features: deque[torch.Tensor] = deque(maxlen=HISTORY_LEN)
        self._prev_road: torch.Tensor | None = None
        self._prev_wide: torch.Tensor | None = None

    # -- differentiable building blocks (used by the attack) --------------------------------------

    def openpilot_frames(self, nurec_rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """NuRec wide RGB (H,W,3) float[0,255] -> (road_fcam, wide_ecam), both (1208,1928,3)."""
        return camera.build_openpilot_frames(nurec_rgb, self.hfov_deg, self.pitch_deg)

    def vision_outputs(self, road_rgb: torch.Tensor, wide_rgb: torch.Tensor,
                       prev_road: torch.Tensor | None = None,
                       prev_wide: torch.Tensor | None = None) -> torch.Tensor:
        """Run the vision model on openpilot-camera RGB. Returns outputs (1576,) with gradients."""
        img = preprocess.rgb_to_model_input(road_rgb, self.warp_main, prev_road)
        big = preprocess.rgb_to_model_input(wide_rgb, self.warp_extra, prev_wide)
        return self.vision(img, big)[0]

    def plan_from_hidden(self, hidden: torch.Tensor,
                         feature_history: list[torch.Tensor]) -> torch.Tensor:
        """Policy forward from a hidden_state and the preceding feature history. Returns plan
        mean position (33,3) with gradients to `hidden`."""
        buf = feature_history + [hidden]
        if len(buf) < HISTORY_LEN:                 # cold start: left-pad by repeating the oldest
            buf = [buf[0]] * (HISTORY_LEN - len(buf)) + buf
        feats = torch.stack(buf[-HISTORY_LEN:], dim=0).unsqueeze(0)      # (1,25,512)
        desire = torch.zeros(1, HISTORY_LEN, 8, device=hidden.device)
        plan = self.policy(desire, self.traffic, feats)[0, PLAN_SLICE]
        mean = plan[: PLAN_IDX_N * PLAN_WIDTH].reshape(PLAN_IDX_N, PLAN_WIDTH)
        return mean[:, 0:3]                                              # position (x,y,z)

    # -- stateful stack path (no grad) ------------------------------------------------------------

    @torch.no_grad()
    def prime(self, nurec_frames: list[torch.Tensor]) -> None:
        """Warm the temporal state with the scene's recent recorded frames (oldest->newest).

        openpilot infers speed from optical flow between frames, so a cold single-frame start reads
        as stopped. Priming with the real preceding frames gives a moving plan from the first
        decision (the ego was already driving)."""
        for rgb in nurec_frames:
            road, wide = self.openpilot_frames(rgb)
            hidden = self.vision_outputs(road, wide, self._prev_road, self._prev_wide)[HIDDEN_SLICE]
            self._features.append(hidden)
            self._prev_road, self._prev_wide = road, wide

    @torch.no_grad()
    def step(self, nurec_rgb: torch.Tensor) -> np.ndarray:
        """Advance one decision from a NuRec wide frame. Returns the planned path (33,3) ndarray."""
        road, wide = self.openpilot_frames(nurec_rgb)
        vout = self.vision_outputs(road, wide, self._prev_road, self._prev_wide)
        hidden = vout[HIDDEN_SLICE]
        position = self.plan_from_hidden(hidden, list(self._features))
        self.last_lanes = ego_lane_polylines(vout)       # (2, 33, 3) rig-frame ego-lane boundaries
        self._features.append(hidden)
        self._prev_road, self._prev_wide = road, wide
        return position.cpu().numpy()
