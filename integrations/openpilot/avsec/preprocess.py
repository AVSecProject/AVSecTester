"""Differentiable RGB -> vision-model input, a faithful torch port of openpilot's camera warp.

openpilot's `modeld` turns a camera frame into the vision model's `(1,12,128,256)` input with a
precompiled warp (`selfdrive/modeld/compile_warp.py`):

    camera RGB --(rgb_to_nv12, BT.601)--> YUV planes
             --(nearest-neighbour perspective warp with a 3x3 M_inv)--> model-frame YUV (512x256)
             --(space-to-depth of Y + U + V)--> 6 channels (128x256)
             --(stack oldest+newest frame)--> (1,12,128,256)

This module reproduces that chain in torch so gradients flow from the model input to the camera
pixels. Unlike the in-container probe (`white_box/attack/preprocess.py`), this reads the YUV planes
with their natural row stride (= width), i.e. the **aligned** read a real comma device performs via
its ISP. (The `tools/sim` camera daemon packs tightly and the warp then shears; that shear is a sim
artifact, not what the deployed model sees on hardware.) So this path represents the real on-car
model input and gives the model high-confidence lane detection.

Nearest-neighbour sampling (`round().clip()`) is non-differentiable in the sampling coordinates but
differentiable in the sampled pixel *values* -- exactly what a pixel-value attack needs.
"""
from __future__ import annotations

import torch

CAM_W, CAM_H = 1928, 1208
MODEL_W, MODEL_H = 512, 256


def rgb_to_yuv_planes(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """RGB (H,W,3) float [0,255] -> (Y (H,W), U (H/2,W/2), V (H/2,W/2)), BT.601.

    Mirrors tools/sim/lib/camerad.py:rgb_to_nv12 without the integer `>>` truncation (sub-LSB).
    """
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = (((b * 13 + g * 65 + r * 33) + 64) / 128.0 + 16.0).clamp(0, 255)

    def box(c: torch.Tensor) -> torch.Tensor:
        return (c[0::2, 0::2] + c[0::2, 1::2] + c[1::2, 0::2] + c[1::2, 1::2] + 2) / 4.0

    rs, gs, bs = box(r), box(g), box(b)
    u = ((bs * 56 - gs * 37 - rs * 19 + 0x8080) / 256.0).clamp(0, 255)
    v = ((rs * 56 - gs * 47 - bs * 9 + 0x8080) / 256.0).clamp(0, 255)
    return y, u, v


def _warp_plane(plane: torch.Tensor, m_inv: torch.Tensor, dst_w: int, dst_h: int) -> torch.Tensor:
    """Nearest-neighbour perspective gather of a 2D plane. `m_inv` maps dst(model)->src(plane)."""
    src_h, src_w = plane.shape
    dev = plane.device
    xs = torch.arange(dst_w, device=dev, dtype=torch.float32).reshape(1, dst_w).expand(dst_h, dst_w).reshape(-1)
    ys = torch.arange(dst_h, device=dev, dtype=torch.float32).reshape(dst_h, 1).expand(dst_h, dst_w).reshape(-1)
    sx = m_inv[0, 0] * xs + m_inv[0, 1] * ys + m_inv[0, 2]
    sy = m_inv[1, 0] * xs + m_inv[1, 1] * ys + m_inv[1, 2]
    sw = m_inv[2, 0] * xs + m_inv[2, 1] * ys + m_inv[2, 2]
    sx, sy = sx / sw, sy / sw
    x_nn = sx.round().clamp(0, src_w - 1).long()
    y_nn = sy.round().clamp(0, src_h - 1).long()
    flat = plane.reshape(-1)
    return flat[(y_nn * src_w + x_nn)].reshape(dst_h, dst_w)


# UV warp matrix = UV_SCALE @ M_inv @ UV_SCALE_INV (half resolution), an elementwise rescale.
_UV_SCALE = torch.tensor([[1.0, 1.0, 0.5], [1.0, 1.0, 0.5], [2.0, 2.0, 1.0]])


def frame_to_6ch(rgb: torch.Tensor, m_inv: torch.Tensor) -> torch.Tensor:
    """RGB (H,W,3) float[0,255] + 3x3 M_inv -> one warped 6-channel YUV frame (6,128,256)."""
    y, u, v = rgb_to_yuv_planes(rgb)
    m_uv = m_inv * _UV_SCALE.to(m_inv.device)
    y_w = _warp_plane(y, m_inv, MODEL_W, MODEL_H)                 # (256,512)
    u_w = _warp_plane(u, m_uv, MODEL_W // 2, MODEL_H // 2)        # (128,256)
    v_w = _warp_plane(v, m_uv, MODEL_W // 2, MODEL_H // 2)
    ch0 = y_w[0:MODEL_H:2, 0::2]
    ch1 = y_w[1:MODEL_H:2, 0::2]
    ch2 = y_w[0:MODEL_H:2, 1::2]
    ch3 = y_w[1:MODEL_H:2, 1::2]
    return torch.stack([ch0, ch1, ch2, ch3, u_w, v_w], dim=0)    # (6,128,256)


def rgb_to_model_input(rgb: torch.Tensor, m_inv: torch.Tensor,
                       prev_rgb: torch.Tensor | None = None) -> torch.Tensor:
    """RGB (H,W,3) float[0,255] + 3x3 M_inv -> (1,12,128,256) vision input.

    The 12 channels are the oldest and newest buffered frame. With `prev_rgb` the temporal pair is
    (prev, current); for a cold start (`prev_rgb=None`) the current frame is repeated, matching how
    modeld warms up before its ring buffer fills.
    """
    cur = frame_to_6ch(rgb, m_inv)
    old = cur if prev_rgb is None else frame_to_6ch(prev_rgb, m_inv)
    return torch.cat([old, cur], dim=0).unsqueeze(0)             # (1,12,128,256)
