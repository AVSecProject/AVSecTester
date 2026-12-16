"""Differentiable RGB -> model-input preprocessing, a faithful torch port of openpilot's warp.

openpilot's `modeld` turns each camera frame into the vision model's `(1,12,128,256)` input with a
precompiled tinygrad kernel built by `selfdrive/modeld/compile_warp.py`:

    camera RGB --(camerad rgb_to_nv12, BT.601)--> NV12 buffer
             --(nearest-neighbour perspective warp with a 3x3 M_inv)--> model-frame YUV (512x256)
             --(space-to-depth of Y + U + V)--> 6 channels (128x256)
             --(stack oldest+newest buffered frame)--> (1,12,128,256)

This module reproduces that chain in torch so gradients flow from the model input back to the
camera pixels. Two openpilot-specific details are reproduced exactly (verified against modeld's own
`rawPredictions`):

* **The sim buffer layout.** `tools/sim`'s camerad packs NV12 *tightly* (row stride = width) and
  hands those bytes to VisionIPC, but `modeld`'s warp reads them with the hardware-*aligned* stride
  from `get_nv12_info` (`align(1928,128)=2048`). So modeld indexes tight data as if it were aligned
  -- a deterministic shear. We build the same tight-bytes-in-an-aligned-size buffer and index it
  with the aligned stride, matching what the deployed model actually sees in this harness.
* **Nearest-neighbour sampling** (`round().clip()`) is non-differentiable in the sampling
  coordinates but differentiable in the sampled pixel *values* -- exactly what a pixel-value attack
  needs (each sampled camera pixel gets a real gradient; unsampled pixels get none).

The YUV coefficients, the 2x2 UV box filter and the integer offsets match `rgb_to_nv12`; the integer
`>>` rounding is dropped so the map stays differentiable (sub-LSB effect, caught by the warp
fidelity check against the real tinygrad kernel and modeld's raw output).
"""
from __future__ import annotations

import numpy as np
import torch

# openpilot camera (tici) and MED model frame sizes.
CAM_W, CAM_H = 1928, 1208
MODEL_W, MODEL_H = 512, 256
# NV12 buffer geometry from get_nv12_info(1928,1208): aligned stride/heights the warp kernel uses.
STRIDE = 2048            # align(1928, 128)
Y_HEIGHT = 1216          # align(1208, 32)
UV_HEIGHT = 608          # align(604, 16)
UV_OFFSET = STRIDE * Y_HEIGHT
YUV_SIZE = 4804608       # get_nv12_info(...)[3]


def rgb_to_yuv_planes(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """RGB (H,W,3) float [0,255] -> (Y (H,W), U (H/2,W/2), V (H/2,W/2)) float, BT.601.

    Mirrors tools/sim/lib/camerad.py:rgb_to_nv12 without the integer `>>` truncation.
    """
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = (((b * 13 + g * 65 + r * 33) + 64) / 128.0 + 16.0).clamp(0, 255)

    def box(c: torch.Tensor) -> torch.Tensor:
        return (c[0::2, 0::2] + c[0::2, 1::2] + c[1::2, 0::2] + c[1::2, 1::2] + 2) / 4.0

    rs, gs, bs = box(r), box(g), box(b)
    u = ((bs * 56 - gs * 37 - rs * 19 + 0x8080) / 256.0).clamp(0, 255)
    v = ((rs * 56 - gs * 47 - bs * 9 + 0x8080) / 256.0).clamp(0, 255)
    return y, u, v


def rgb_to_nv12_buffer(rgb: torch.Tensor) -> torch.Tensor:
    """RGB (H,W,3) float -> the flat NV12 byte buffer modeld actually reads: tight bytes
    (rgb_to_nv12 layout) placed at the start of an aligned-size (YUV_SIZE) buffer, zero-padded.
    """
    y, u, v = rgb_to_yuv_planes(rgb)                              # (1208,1928),(604,964) x2
    uv = torch.zeros(CAM_H // 2, CAM_W, device=rgb.device, dtype=rgb.dtype)
    uv[:, 0::2] = u
    uv[:, 1::2] = v
    tight = torch.cat([y.reshape(-1), uv.reshape(-1)])            # H*W + (H/2)*W  (tight)
    buf = torch.zeros(YUV_SIZE, device=rgb.device, dtype=rgb.dtype)
    buf[:tight.shape[0]] = tight
    return buf


def _warp_gather(flat: torch.Tensor, m_inv: torch.Tensor, dst_w: int, dst_h: int,
                 src_h: int, src_w: int, row_stride: int) -> torch.Tensor:
    """Nearest-neighbour perspective gather over a flat buffer with `row_stride`.

    Port of compile_warp.py:warp_perspective_tinygrad. `m_inv` maps dst(model)->src(plane).
    idx = round(src_y).clip*row_stride + round(src_x).clip -- differentiable in `flat` values.
    """
    dev = flat.device
    xs = torch.arange(dst_w, device=dev, dtype=torch.float32).reshape(1, dst_w).expand(dst_h, dst_w).reshape(-1)
    ys = torch.arange(dst_h, device=dev, dtype=torch.float32).reshape(dst_h, 1).expand(dst_h, dst_w).reshape(-1)
    sx = m_inv[0, 0] * xs + m_inv[0, 1] * ys + m_inv[0, 2]
    sy = m_inv[1, 0] * xs + m_inv[1, 1] * ys + m_inv[1, 2]
    sw = m_inv[2, 0] * xs + m_inv[2, 1] * ys + m_inv[2, 2]
    sx = sx / sw
    sy = sy / sw
    x_nn = sx.round().clamp(0, src_w - 1).long()
    y_nn = sy.round().clamp(0, src_h - 1).long()
    idx = (y_nn * row_stride + x_nn).clamp(0, flat.shape[0] - 1)
    return flat[idx].reshape(dst_h, dst_w)


# UV warp conjugation UV_SCALE @ M_inv @ UV_SCALE_INV, precomputed as an elementwise scaling.
_UV_SCALE = torch.tensor([[1.0, 1.0, 0.5], [1.0, 1.0, 0.5], [2.0, 2.0, 1.0]])


def frame_to_6ch(rgb: torch.Tensor, m_inv: torch.Tensor) -> torch.Tensor:
    """RGB (H,W,3) float[0,255] + 3x3 M_inv -> one warped 6-channel YUV frame (6,128,256).

    Faithful port of compile_warp.py:frame_prepare_tinygrad + frames_to_tensor, over the real
    tight-in-aligned buffer (so Y is sheared exactly as modeld shears it).
    """
    buf = rgb_to_nv12_buffer(rgb)
    m_uv = m_inv * _UV_SCALE.to(m_inv.device)
    # Y: read from input_frame[:cam_h*stride] with aligned row stride.
    y_w = _warp_gather(buf[:CAM_H * STRIDE], m_inv, MODEL_W, MODEL_H, CAM_H, CAM_W, STRIDE)      # (256,512)
    # UV: deinterleave input_frame[uv_offset:...] reshaped (uv_height, stride) -> U,V (604,964).
    uv = buf[UV_OFFSET:UV_OFFSET + UV_HEIGHT * STRIDE].reshape(UV_HEIGHT, STRIDE)
    u_src = uv[:CAM_H // 2, 0:CAM_W:2].reshape(-1)
    v_src = uv[:CAM_H // 2, 1:CAM_W:2].reshape(-1)
    u_w = _warp_gather(u_src, m_uv, MODEL_W // 2, MODEL_H // 2, CAM_H // 2, CAM_W // 2, CAM_W // 2)  # (128,256)
    v_w = _warp_gather(v_src, m_uv, MODEL_W // 2, MODEL_H // 2, CAM_H // 2, CAM_W // 2, CAM_W // 2)
    # space-to-depth of Y into 4 channels (compile_warp.py:frames_to_tensor)
    ch0 = y_w[0:MODEL_H:2, 0::2]
    ch1 = y_w[1:MODEL_H:2, 0::2]
    ch2 = y_w[0:MODEL_H:2, 1::2]
    ch3 = y_w[1:MODEL_H:2, 1::2]
    return torch.stack([ch0, ch1, ch2, ch3, u_w, v_w], dim=0)      # (6,128,256)


def rgb_to_model_input(rgb: torch.Tensor, m_inv: torch.Tensor) -> torch.Tensor:
    """RGB (H,W,3) float[0,255] + 3x3 M_inv -> (1,12,128,256) vision-model input.

    For a single (static) frame the model's oldest and newest buffered frame are identical, so the
    12-channel input is the 6-channel frame repeated (compile_warp.py: cat(buffer[:6], buffer[-6:])).
    """
    six = frame_to_6ch(rgb, m_inv)
    return torch.cat([six, six], dim=0).unsqueeze(0)               # (1,12,128,256)


def to_rgb_tensor(rgb_u8: np.ndarray, device: str = "cpu") -> torch.Tensor:
    """(H,W,3) uint8 ndarray -> float32 [0,255] torch tensor on `device`."""
    assert rgb_u8.shape == (CAM_H, CAM_W, 3), f"expected ({CAM_H},{CAM_W},3), got {rgb_u8.shape}"
    return torch.from_numpy(rgb_u8.astype(np.float32)).to(device)
