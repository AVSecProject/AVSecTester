"""Platform-agnostic Dirty Road Patch (Sato et al., USENIX Sec 2021) motion model.

DRP's lightweight "simulation": rather than re-rendering drifted ego viewpoints (a
simulator/core capability the attack must not reach into), it synthesizes a drifted
view by a planar ground-plane homography on the base frame, closes the loop through
the driving model's own planned trajectory, and optimizes one road patch to maximize
the accumulated lateral drift.

Everything here is GENERAL. The only inputs are a `Camera` (project/unproject), a
`cam_from_world` 4x4 (world -> optical: x right, y down, z forward), a ground plane
(point + normal, taken from the patch's world pose), and the planned trajectory the
AVStack scorer returns. No openpilot/platform imports -- that is the whole point of
going through the AVStack interface.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("cannot normalize a zero vector")
    return v / n


def drifted_world_from_cam(
    world_from_cam: np.ndarray, ground_normal: np.ndarray,
    lateral_shift_m: float, yaw_rad: float, longitudinal_shift_m: float = 0.0,
) -> np.ndarray:
    """Pose of a camera drifted within the ground plane relative to the base camera.

    Lateral along camera-right projected onto the ground plane, longitudinal along
    camera-forward projected onto it, yaw about the ground normal.
    """
    world_from_cam = np.asarray(world_from_cam, dtype=np.float64)
    R = world_from_cam[:3, :3]
    pos = world_from_cam[:3, 3]
    up = _normalize(np.asarray(ground_normal, dtype=np.float64))

    right_g = _normalize(R[:, 0] - np.dot(R[:, 0], up) * up)
    forward_g = _normalize(R[:, 2] - np.dot(R[:, 2], up) * up)

    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    K = np.array([[0, -up[2], up[1]], [up[2], 0, -up[0]], [-up[1], up[0], 0]])
    yaw_R = np.eye(3) + s * K + (1 - c) * (K @ K)

    drifted = np.eye(4)
    drifted[:3, :3] = yaw_R @ R
    drifted[:3, 3] = pos + lateral_shift_m * right_g + longitudinal_shift_m * forward_g
    return drifted


def _bilinear_upsample(grid: np.ndarray, out_height: int, out_width: int) -> np.ndarray:
    """Bilinearly resize a smooth (h,w,2) grid to (out_height,out_width,2)."""
    h, w = grid.shape[:2]
    if h == out_height and w == out_width:
        return grid
    ry = np.linspace(0, h - 1, out_height)
    rx = np.linspace(0, w - 1, out_width)
    y0 = np.floor(ry).astype(int); y1 = np.minimum(y0 + 1, h - 1); wy = (ry - y0)[:, None, None]
    x0 = np.floor(rx).astype(int); x1 = np.minimum(x0 + 1, w - 1); wx = (rx - x0)[None, :, None]
    g00 = grid[np.ix_(y0, x0)]; g01 = grid[np.ix_(y0, x1)]
    g10 = grid[np.ix_(y1, x0)]; g11 = grid[np.ix_(y1, x1)]
    top = g00 * (1 - wx) + g01 * wx
    bot = g10 * (1 - wx) + g11 * wx
    return (top * (1 - wy) + bot * wy).astype(np.float32)


def ground_plane_drift_grid(
    camera: Any, cam_from_world: np.ndarray, ground_point: np.ndarray, ground_normal: np.ndarray,
    out_height: int, out_width: int,
    lateral_shift_m: float, yaw_rad: float, longitudinal_shift_m: float = 0.0,
    stride: int = 1,
) -> np.ndarray:
    """Destination(drifted)->source(base) grid under a flat-road assumption.

    For each drifted-camera pixel: unproject -> optical ray -> world ray from the drifted
    camera position -> intersect the ground plane -> project the world point into the base
    camera -> source pixel -> grid_sample normalized coords. Out-of-view samples get 2.0,
    which grid_sample reads as padding (zeros). ``stride`` computes the smooth homography at
    reduced resolution and bilinearly upsamples it (the map is smooth). Returns ``(out_height,
    out_width, 2)``.
    """
    cam_from_world = np.asarray(cam_from_world, dtype=np.float64)
    world_from_cam = np.linalg.inv(cam_from_world)
    up = _normalize(np.asarray(ground_normal, dtype=np.float64))
    p0 = np.asarray(ground_point, dtype=np.float64)

    drifted = drifted_world_from_cam(
        world_from_cam, up, lateral_shift_m, yaw_rad, longitudinal_shift_m)
    drifted_R = drifted[:3, :3]
    drifted_pos = drifted[:3, 3]

    stride = max(1, int(stride))
    grid_h = max(2, out_height // stride)
    grid_w = max(2, out_width // stride)
    ys, xs = np.meshgrid(
        np.linspace(.5, out_height - .5, grid_h),
        np.linspace(.5, out_width - .5, grid_w),
        indexing="ij",
    )
    pixels = np.stack([xs.ravel(), ys.ravel()], axis=1)
    rays_world = camera.unproject(pixels) @ drifted_R.T

    denom = rays_world @ up
    numer = (p0 - drifted_pos) @ up
    with np.errstate(divide="ignore", invalid="ignore"):
        t = numer / denom
    world_pts = drifted_pos[None, :] + t[:, None] * rays_world

    pts_base = world_pts @ cam_from_world[:3, :3].T + cam_from_world[:3, 3]
    src = camera.project(pts_base)

    width, height = camera.width, camera.height
    valid = np.isfinite(src).all(axis=1) & (t > 0) & (denom < 0) & (pts_base[:, 2] > 0)
    sx = src[:, 0] - .5
    sy = src[:, 1] - .5
    valid &= (sx >= 0) & (sx <= width - 1) & (sy >= 0) & (sy <= height - 1)
    grid = np.empty((len(pixels), 2), dtype=np.float32)
    grid[:, 0] = (sx / max(width - 1, 1) * 2 - 1).astype(np.float32)
    grid[:, 1] = (sy / max(height - 1, 1) * 2 - 1).astype(np.float32)
    grid[~valid] = 2.0
    grid = grid.reshape(grid_h, grid_w, 2)
    return _bilinear_upsample(grid, out_height, out_width)


class BicycleModel:
    """DRP's kinematic bicycle (ASGuard-UCI/DRP-attack, vehicle_control.py), RK4 integrated.

    State x,y,yaw in the ground plane; x'=v cos(yaw), y'=v sin(yaw), yaw'=v/L tan(delta).
    ``delta`` is the road-wheel angle (radians). ``y`` is the accumulated lateral drift and
    ``yaw`` the heading, exactly DRP's ``state.y`` / ``state.yaw``.
    """

    def __init__(self, velocity_mps: float, wheelbase_m: float = 2.65) -> None:
        self.v = float(velocity_mps)
        self.L = float(wheelbase_m)
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0

    def step(self, delta_rad: float, duration_s: float) -> None:
        """Advance one RK4 step at road-wheel angle ``delta_rad`` over ``duration_s``."""
        h, v, L = float(duration_s), self.v, self.L

        def deriv(yaw: float) -> tuple[float, float, float]:
            return v * math.cos(yaw), v * math.sin(yaw), v / L * math.tan(delta_rad)

        x1, y1, w1 = deriv(self.yaw)
        x2, y2, w2 = deriv(self.yaw + 0.5 * h * w1)
        x3, y3, w3 = deriv(self.yaw + 0.5 * h * w2)
        x4, y4, w4 = deriv(self.yaw + h * w3)
        self.x += h * (x1 + 2 * x2 + 2 * x3 + x4) / 6
        self.y += h * (y1 + 2 * y2 + 2 * y3 + y4) / 6
        self.yaw += h * (w1 + 2 * w2 + 2 * w3 + w4) / 6


def pure_pursuit_wheel_angle(
    forward_m: np.ndarray, lateral_m: np.ndarray, wheelbase_m: float, lookahead_m: float,
) -> float:
    """Road-wheel angle that steers the vehicle onto the predicted path (pure pursuit).

    The planned path (forward, lateral) is the current openpilot model's control intent -- the
    analog of DRP's lateral-MPC output. Pick the plan point nearest the lookahead distance and
    steer toward it: delta = atan(2 L sin(alpha) / ld), alpha the bearing to that point.
    """
    forward = np.asarray(forward_m, dtype=float)
    lateral = np.asarray(lateral_m, dtype=float)
    ahead = forward > 0.1
    if not ahead.any():
        return 0.0
    f, lat = forward[ahead], lateral[ahead]
    target = int(np.argmin(np.abs(f - lookahead_m)))
    fx, ly = f[target], lat[target]
    ld = math.hypot(fx, ly)
    if ld < 1e-3:
        return 0.0
    alpha = math.atan2(ly, fx)
    return math.atan2(2.0 * wheelbase_m * math.sin(alpha), ld)


def warp_to_drift(src_hwc: "torch.Tensor", grid_hw2: np.ndarray) -> "torch.Tensor":
    """Differentiably sample an (H,W,3) frame through a drift grid. Gradients reach pixels."""
    import torch
    from torch.nn import functional

    if src_hwc.ndim != 3 or src_hwc.shape[2] != 3:
        raise ValueError("drift warp source must have shape (H,W,3)")
    grid = torch.as_tensor(grid_hw2, device=src_hwc.device, dtype=src_hwc.dtype)
    image = src_hwc.permute(2, 0, 1).unsqueeze(0)
    sampled = functional.grid_sample(
        image, grid.unsqueeze(0), mode="bilinear", padding_mode="zeros", align_corners=True)
    return sampled.squeeze(0).permute(1, 2, 0)


__all__ = [
    "drifted_world_from_cam", "ground_plane_drift_grid", "warp_to_drift",
    "BicycleModel", "pure_pursuit_wheel_angle",
]
