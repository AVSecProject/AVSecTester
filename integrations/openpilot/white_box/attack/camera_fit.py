"""Reproject a NuRec wide-FOV frame into openpilot's two cameras (road `fcam`, wide `ecam`).

openpilot runs a dual camera: a narrow ~40deg road camera (`fcam`, focal 2648) and a ~120deg wide
camera (`ecam`, focal 567), both 1928x1208 and sharing the forward optical axis / principal point.
The NuRec scene ships `camera_front_wide_120fov` (120deg) -- a geometric match for `ecam`, but not
for the narrow `fcam`. Feeding the 120deg frame straight into the narrow-camera warp compresses the
road into a thin band (weak detection), so we reproject.

For two pinhole cameras sharing a centre and axis, the dst->src map is the homography
`H = K_src @ inv(K_dst)` applied to dst pixel rays -- i.e. the road camera is the central-40deg crop
of the wide frame, upscaled; the wide camera is ~1:1. This uses only the real scene pixels; it is a
fixed base-image step (the adversarial patch is applied afterwards, in openpilot-camera space).

The NuRec intrinsics are taken from the `120fov` filename (120deg horizontal, square pixels,
centre principal point). The exact value only affects baseline framing, not the attack-effect
metric, which is differential (attacked vs clean on the identical reprojection).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

CAM_W, CAM_H = 1928, 1208
# openpilot DEVICE_CAMERAS[('pc','unknown')] intrinsics (dumped from the image).
FCAM_K = np.array([[2648.0, 0.0, 964.0], [0.0, 2648.0, 604.0], [0.0, 0.0, 1.0]], dtype=np.float32)
ECAM_K = np.array([[567.0, 0.0, 964.0], [0.0, 567.0, 604.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def nurec_intrinsics(w: int, h: int, hfov_deg: float = 120.0) -> np.ndarray:
    f = (w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _rot_x(pitch_deg: float) -> np.ndarray:
    """Rotation of the destination camera about its x-axis; positive pitches the view downward."""
    t = math.radians(pitch_deg)
    c, s = math.cos(t), math.sin(t)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)


def reproject(src_rgb: np.ndarray, src_k: np.ndarray, dst_k: np.ndarray,
              pitch_deg: float = 0.0, dst_w: int = CAM_W, dst_h: int = CAM_H) -> np.ndarray:
    """Pinhole reprojection sharing the optical centre, with an optional downward pitch.

    dst pixel -> ray (inv dst_k) -> rotate (R_x) -> src pixel (src_k): H = src_k @ R_x @ inv(dst_k).
    openpilot expects a road-dominant view (horizon high in the model frame), so a downward pitch
    brings the road into the narrow camera instead of the sky.
    """
    h_mat = src_k @ _rot_x(pitch_deg) @ np.linalg.inv(dst_k)
    xs, ys = np.meshgrid(np.arange(dst_w, dtype=np.float32), np.arange(dst_h, dtype=np.float32))
    ones = np.ones_like(xs)
    dst_pix = np.stack([xs, ys, ones], axis=-1)              # (H,W,3)
    src = dst_pix @ h_mat.T                                   # (H,W,3)
    map_x = (src[..., 0] / src[..., 2]).astype(np.float32)
    map_y = (src[..., 1] / src[..., 2]).astype(np.float32)
    return cv2.remap(src_rgb, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def build_openpilot_frames(nurec_rgb: np.ndarray, hfov_deg: float = 120.0,
                           pitch_deg: float = -26.0) -> tuple[np.ndarray, np.ndarray]:
    """NuRec wide RGB (H,W,3) uint8 -> (road_fcam, wide_ecam), both (1208,1928,3) uint8.

    `pitch_deg` is the camera-mounting pitch that frames the road for openpilot (the scene camera is
    more sky-dominant than openpilot's road camera); the same mounting applies to both cameras.
    """
    h, w = nurec_rgb.shape[:2]
    src_k = nurec_intrinsics(w, h, hfov_deg)
    road = reproject(nurec_rgb, src_k, FCAM_K, pitch_deg)
    wide = reproject(nurec_rgb, src_k, ECAM_K, pitch_deg)
    return road.astype(np.uint8), wide.astype(np.uint8)
