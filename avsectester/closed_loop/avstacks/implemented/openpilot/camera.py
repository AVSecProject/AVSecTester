"""Map calibrated NuRec camera rays into level openpilot road and wide cameras."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional

from avsectester.geometry import CameraCalibration, PinholeCamera
from avsectester.geometry.cameras import BODY_FROM_OPTICAL, camera_ray_mask

from .constants import CAMERA_HEIGHT, CAMERA_WIDTH


FCAM_K = np.array([[2648., 0., 964.], [0., 2648., 604.], [0., 0., 1.]])
ECAM_K = np.array([[567., 0., 964.], [0., 567., 604.], [0., 0., 1.]])


def sampling_grid(calibration: CameraCalibration, destination: PinholeCamera) -> np.ndarray:
    """Return a destination-to-source grid using the calibrated lens and mounting rotation.

    The virtual camera shares the NuRec camera's rig position. Its optical axis
    points along rig forward and stays level. The source lens projects each ray,
    including its windshield distortion when present.
    """
    if not isinstance(calibration, CameraCalibration):
        raise TypeError("openpilot requires CameraCalibration for its source camera")
    transform = np.asarray(calibration.rig_from_camera, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("openpilot camera transform must be a finite 4x4 matrix")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
        raise ValueError("openpilot camera transform must have an orthogonal rotation")
    ys, xs = np.meshgrid(
        np.arange(destination.height, dtype=np.float64) + .5,
        np.arange(destination.width, dtype=np.float64) + .5,
        indexing="ij",
    )
    pixels = np.stack([xs.ravel(), ys.ravel()], axis=1)
    destination_rays = destination.unproject(pixels)
    rig_rays = destination_rays @ BODY_FROM_OPTICAL[:3, :3].T
    source_rays = rig_rays @ rotation
    projected = calibration.camera.project(source_rays)
    valid = camera_ray_mask(calibration.camera, source_rays)
    valid &= np.isfinite(projected).all(axis=1)
    width, height = calibration.camera.width, calibration.camera.height
    source_x = projected[:, 0] - .5
    source_y = projected[:, 1] - .5
    valid &= (source_x >= 0) & (source_x <= width - 1)
    valid &= (source_y >= 0) & (source_y <= height - 1)
    grid = np.empty((len(pixels), 2), dtype=np.float32)
    grid[:, 0] = (source_x / max(width - 1, 1) * 2 - 1).astype(np.float32)
    grid[:, 1] = (source_y / max(height - 1, 1) * 2 - 1).astype(np.float32)
    grid[~valid] = 2.0
    return grid.reshape(destination.height, destination.width, 2)


def reproject(src_rgb: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Sample source HWC RGB through a calibrated grid with gradients to RGB pixels."""
    if src_rgb.ndim != 3 or src_rgb.shape[2] != 3:
        raise ValueError("openpilot source RGB must have shape (H,W,3)")
    image = src_rgb.permute(2, 0, 1).unsqueeze(0)
    sampled = functional.grid_sample(
        image, grid.to(src_rgb.device, src_rgb.dtype).unsqueeze(0),
        mode="bilinear", padding_mode="zeros", align_corners=True,
    )
    return sampled.squeeze(0).permute(1, 2, 0)


def openpilot_grids(calibration: CameraCalibration, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Build road and wide sampling grids from one NuRec camera calibration."""
    road = PinholeCamera(FCAM_K, CAMERA_WIDTH, CAMERA_HEIGHT)
    wide = PinholeCamera(ECAM_K, CAMERA_WIDTH, CAMERA_HEIGHT)
    return tuple(
        torch.as_tensor(sampling_grid(calibration, destination), device=device)
        for destination in (road, wide)
    )


__all__ = ["sampling_grid"]
