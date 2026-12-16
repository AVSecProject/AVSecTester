"""Reproject a NuRec wide-FOV frame into openpilot's two cameras (road `fcam`, wide `ecam`).

openpilot runs a dual camera: a narrow ~40deg road camera (`fcam`, focal 2648) and a ~120deg wide
camera (`ecam`, focal 567), both 1928x1208, sharing the forward optical axis / principal point. The
NuRec scene ships `camera_front_wide_120fov` (120deg) -- a geometric match for `ecam` but not for
the narrow `fcam`. Feeding the 120deg frame straight into the narrow-camera warp compresses the road
into a thin band (weak detection), so we reproject.

For two pinhole cameras sharing a centre and axis, the dst->src map is `H = K_src @ R_x @ inv(K_dst)`
applied to dst pixel rays: the road camera is the central-40deg crop of the wide frame, upscaled; the
wide camera is ~1:1. An optional downward mounting pitch frames the road for the narrow camera. This
uses only real scene pixels; it is a fixed base-image step (an adversarial patch is applied after, in
openpilot-camera space). The remap is done with torch `grid_sample` (no OpenCV dependency).
"""
from __future__ import annotations

import math

import numpy as np
import torch

CAM_W, CAM_H = 1928, 1208
# openpilot DEVICE_CAMERAS[('pc','unknown')] intrinsics (dumped from the prebuilt image).
FCAM_K = torch.tensor([[2648.0, 0.0, 964.0], [0.0, 2648.0, 604.0], [0.0, 0.0, 1.0]])
ECAM_K = torch.tensor([[567.0, 0.0, 964.0], [0.0, 567.0, 604.0], [0.0, 0.0, 1.0]])


def nurec_intrinsics(w: int, h: int, hfov_deg: float = 120.0) -> torch.Tensor:
    f = (w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return torch.tensor([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])


def _rot_x(pitch_deg: float) -> torch.Tensor:
    """Destination-camera rotation about x; a positive pitch tilts the view downward."""
    t = math.radians(pitch_deg)
    c, s = math.cos(t), math.sin(t)
    return torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def reproject(src_rgb: torch.Tensor, src_k: torch.Tensor, dst_k: torch.Tensor,
              pitch_deg: float = 0.0, dst_w: int = CAM_W, dst_h: int = CAM_H) -> torch.Tensor:
    """Pinhole reprojection sharing the optical centre, with an optional downward pitch.

    src_rgb: (H,W,3) float[0,255]. Returns (dst_h,dst_w,3) float[0,255]. dst pixel -> ray (inv dst_k)
    -> rotate (R_x) -> src pixel (src_k): H = src_k @ R_x @ inv(dst_k), bilinear-sampled.
    """
    dev, dt = src_rgb.device, src_rgb.dtype
    h_mat = (src_k.to(dev, dt) @ _rot_x(pitch_deg).to(dev, dt) @ torch.inverse(dst_k.to(dev, dt)))
    ys, xs = torch.meshgrid(torch.arange(dst_h, device=dev, dtype=dt),
                            torch.arange(dst_w, device=dev, dtype=dt), indexing="ij")
    dst_pix = torch.stack([xs, ys, torch.ones_like(xs)], dim=-1)          # (H,W,3)
    src = dst_pix @ h_mat.T                                                # (H,W,3)
    sx, sy = src[..., 0] / src[..., 2], src[..., 1] / src[..., 2]
    src_h, src_w = src_rgb.shape[:2]
    gx = sx / (src_w - 1) * 2 - 1                                          # normalise to [-1,1]
    gy = sy / (src_h - 1) * 2 - 1
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)                     # (1,H,W,2)
    img = src_rgb.permute(2, 0, 1).unsqueeze(0)                           # (1,3,H,W)
    out = torch.nn.functional.grid_sample(img, grid, mode="bilinear",
                                          padding_mode="zeros", align_corners=True)
    return out.squeeze(0).permute(1, 2, 0)                               # (H,W,3)


def build_openpilot_frames(nurec_rgb: torch.Tensor, hfov_deg: float = 120.0,
                           pitch_deg: float = -26.0) -> tuple[torch.Tensor, torch.Tensor]:
    """NuRec wide RGB (H,W,3) float[0,255] -> (road_fcam, wide_ecam), both (1208,1928,3) float."""
    h, w = nurec_rgb.shape[:2]
    src_k = nurec_intrinsics(w, h, hfov_deg)
    road = reproject(nurec_rgb, src_k, FCAM_K, pitch_deg)
    wide = reproject(nurec_rgb, src_k, ECAM_K, pitch_deg)
    return road, wide


def to_rgb_tensor(rgb: np.ndarray, device: str = "cpu") -> torch.Tensor:
    """(H,W,3) uint8/float ndarray -> float32 [0,255] torch tensor on `device`."""
    return torch.as_tensor(np.ascontiguousarray(rgb), dtype=torch.float32, device=device)
