"""White-box offline phase: PGD a road-region patch to shift openpilot's predicted ego lane.

The patch is optimised on the real deployed vision model run in-process as differentiable torch
(``OpenpilotModel``), through the exact eval chain: patched wide-camera frame -> reproject into
openpilot's road + wide cameras -> warp -> vision -> lane-line outputs. The objective pushes the
near-range ego-lane boundaries laterally toward a target offset. It uses the framework's PGD
optimiser via the standard four-axis contract (data / perturbation / scorer / objective), so the run
plugs into the framework's offline report and stays comparable with the other attacks.

Optimise-on-surrogate / evaluate-on-real collapse here: the differentiable model *is* the deployed
model (traced from the shipped ONNX, verified to ~1e-6), so the optimised patch transfers exactly.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from avsectester.attack.optimization import GradientOptimizer, HideObject
from avsectester.attack.optimization.interface import AdversarialSample, DataSource, Perturbation, Scorer
from avsectester.data_types import TargetSpec, read_camera_rgb
from avsectester.execution.services import RenderRequest

# driving_vision output layout (metadata output_slices): lane_lines mean is the first 264 of the
# 528-long lane_lines slice, reshaped (4 lanes, 33 pts, 2=[y,z]). Ego lane = lines 1 (left) and 2
# (right).
_LANE_LINES = slice(117, 645)
_EGO_LANES = (1, 2)
_NEAR = 15               # near-range trajectory points the objective shifts


def _ego_lane_y(vision_out: Any, near: int) -> Any:
    """Near-range ego-lane boundary y (device frame, +y right): tensor (2, near)."""
    import torch

    lanes = vision_out[_LANE_LINES][:264].reshape(4, 33, 2)[:, :, 0]   # (4 lanes, 33 pts) y
    return torch.stack([lanes[i, :near] for i in _EGO_LANES], dim=0)


@dataclass
class LanePGDOptimization:
    """White-box PGD settings for the lane patch.

    ``optimizer`` is a framework ``PGD``. ``device`` runs the differentiable model (``cuda:0``
    recommended). ``models_dir`` holds the traced ``.pt`` (defaults to the integration's models).
    """

    optimizer: GradientOptimizer
    device: str = "cpu"
    models_dir: str | None = None
    hfov_deg: float = 120.0
    pitch_deg: float = -26.0

    def __post_init__(self) -> None:
        from avsectester.attack.optimization import PGD
        if not isinstance(self.optimizer, PGD):
            raise TypeError("LanePGDOptimization.optimizer must be a PGD optimizer")


class _LanePatch(Perturbation):
    """δ is the box-sized patch in [0,1]; apply overwrites the box region of the clean frame."""

    def __init__(self, box_px: tuple[int, int, int, int], device: str) -> None:
        self.px0, self.py0, self.px1, self.py1 = box_px
        self.device = device

    def init(self):
        import torch
        g = torch.full((3, self.py1 - self.py0, self.px1 - self.px0), 0.5, device=self.device)
        return g.clone().requires_grad_(True)

    def apply(self, sample: AdversarialSample, delta):
        out = sample.x.clone()
        out[:, self.py0:self.py1, self.px0:self.px1] = delta
        return out

    def project(self, delta):
        return delta.clamp(0.0, 1.0)

    def export(self, delta) -> np.ndarray:
        import torch
        patch = (delta.detach().clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        alpha = np.full(patch.shape[:2] + (1,), 255, dtype=np.uint8)
        return np.concatenate([patch, alpha], axis=2)        # (ph,pw,4) uint8 RGBA


class _LaneScorer(Scorer):
    """Differentiable score = MSE of the near ego-lane boundaries to the targeted shifted lane."""

    differentiable = True

    def __init__(self, model, target_y, hfov_deg, pitch_deg):
        self.model, self.target_y = model, target_y
        self.hfov_deg, self.pitch_deg = hfov_deg, pitch_deg

    def target_scores(self, images, targets):
        import torch
        scores = []
        for b in range(images.shape[0]):
            nurec = images[b].permute(1, 2, 0) * 255.0            # (H,W,3) [0,255]
            road, wide = self.model.openpilot_frames(nurec)
            vout = self.model.vision_outputs(road, wide)
            ego = _ego_lane_y(vout, self.target_y.shape[1])
            scores.append(((ego - self.target_y) ** 2).mean())
        return torch.stack(scores)


class _OneSample(DataSource):
    def __init__(self, sample: AdversarialSample) -> None:
        self._sample = sample

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> AdversarialSample:
        if index != 0:
            raise IndexError(index)
        return self._sample


def optimize_patch(attack, context) -> dict:
    """Render the clean base frame, PGD the patch on the real vision model, return artifacts."""
    import torch

    from ..openpilot_model import OpenpilotModel

    opt: LanePGDOptimization = attack.optimization
    camera = getattr(attack, "camera_id", "camera_front_wide_120fov")
    segment = context.metadata[0]
    models_dir = opt.models_dir or str(Path(__file__).resolve().parents[1].parent / "white_box" / "models")
    model = OpenpilotModel(models_dir, device=opt.device, hfov_deg=opt.hfov_deg, pitch_deg=opt.pitch_deg)

    with context.services.session(context.seed) as session:
        render = session.render(RenderRequest(segment.scenario_id, segment.start, camera,
                                              environment=context.environment))
        _, rgb = read_camera_rgb(render.observation, camera)      # (H,W,3) uint8
    clean = torch.as_tensor(rgb, dtype=torch.float32, device=opt.device) / 255.0
    H, W = clean.shape[:2]
    x0, y0, x1, y1 = attack.patch_box
    box_px = (int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H))
    sample_x = clean.permute(2, 0, 1)                             # (3,H,W) [0,1]

    # Clean ego-lane y, then the target: near boundaries shifted by shift_m in the chosen direction.
    with torch.no_grad():
        road, wide = model.openpilot_frames(clean.permute(2, 0, 1).permute(1, 2, 0) * 255.0)
        clean_y = _ego_lane_y(model.vision_outputs(road, wide), _NEAR)
    sign = 1.0 if attack.direction == "right" else -1.0           # device frame +y is right
    target_y = clean_y + sign * attack.shift_m

    perturbation = _LanePatch(box_px, opt.device)
    scorer = _LaneScorer(model, target_y, opt.hfov_deg, opt.pitch_deg)
    sample = AdversarialSample(sample_x, TargetSpec((box_px[0], box_px[1], box_px[2], box_px[3]), "ego_lane"))
    result = opt.optimizer.run(_OneSample(sample), perturbation, scorer, HideObject())

    import logging
    logging.getLogger(__name__).info(
        "lane patch optimised: final MSE=%.4f, clean ego-y near-mean=%.3f m, target shift=%+.2f m",
        result.final_score, float(clean_y.mean()), sign * attack.shift_m)
    return {"patch": result.export[:, :, :3], "box": attack.patch_box, "sensor": camera}
