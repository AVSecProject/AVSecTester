"""Differentiable RGB conversion for openpilot's paired vision input.

The conversion follows openpilot modeld at revision
90a9ef277c3253d8f2ffe77ffb824231411a8dda. It converts calibrated
camera RGB into YUV planes, warps them and stacks frames 0.2 seconds apart.
Nearest-neighbor sampling preserves gradients to sampled pixel values.
"""
from __future__ import annotations

import torch

MODEL_W = 512
'Width in pixels of the warped Y plane.'
MODEL_H = 256
'Height in pixels of the warped Y plane.'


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


def warped_yuv_frame(rgb: torch.Tensor, m_inv: torch.Tensor) -> torch.Tensor:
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
                       prev_rgb: torch.Tensor) -> torch.Tensor:
    """RGB (H,W,3) float[0,255] + 3x3 M_inv -> (1,12,128,256) vision input.

    The 12 channels hold the preceding and current frames. Both are required.
    """
    cur = warped_yuv_frame(rgb, m_inv)
    old = warped_yuv_frame(prev_rgb, m_inv)
    return torch.cat([old, cur], dim=0).unsqueeze(0)             # (1,12,128,256)


__all__ = ['MODEL_W', 'MODEL_H', 'rgb_to_yuv_planes', 'warped_yuv_frame', 'rgb_to_model_input']
