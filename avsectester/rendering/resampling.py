"""Image resampling whose gradients are repeatable on CUDA.

The CUDA backward passes of ``interpolate`` and ``grid_sample`` are not deterministic, and PyTorch
rejects them under ``torch.use_deterministic_algorithms``. The functions here compute the same
values with matrix products and index lookups in that case, so optimization can stay on the GPU.
``deterministic`` overrides this choice.
"""
from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def _use_deterministic(values: torch.Tensor, choice: bool | None) -> bool:
    import torch

    if choice is not None:
        return choice
    return values.is_cuda and torch.are_deterministic_algorithms_enabled()


@lru_cache(maxsize=128)
def _axis_weights(source: int, target: int, mode: str, antialias: bool, device: str) -> torch.Tensor:
    """Return the ``(target, source)`` matrix that ``interpolate`` applies along one image axis."""
    import torch
    import torch.nn.functional as F

    options = {"align_corners": False, "antialias": antialias} if mode == "bicubic" else {}
    with torch.inference_mode(False), torch.no_grad():
        return F.interpolate(torch.eye(source)[None, None], size=(target, source), mode=mode,
                             **options)[0, 0].to(device)


def resize_images(images: torch.Tensor, size: tuple[int, int], *, mode: str,
                  antialias: bool = False, deterministic: bool | None = None) -> torch.Tensor:
    """Resize float ``(B, C, H, W)`` images like ``interpolate`` with ``area`` or ``bicubic`` mode."""
    import torch.nn.functional as F

    if mode not in ("area", "bicubic") or (antialias and mode != "bicubic"):
        raise ValueError("resize_images supports the modes area and bicubic, antialias only with bicubic")
    if not _use_deterministic(images, deterministic):
        options = {"align_corners": False, "antialias": antialias} if mode == "bicubic" else {}
        return F.interpolate(images, size=size, mode=mode, **options)
    height, width = images.shape[-2:]
    rows, columns = (_axis_weights(source, target, mode, antialias, str(images.device)).to(images)
                     for source, target in ((height, size[0]), (width, size[1])))
    return rows @ images @ columns.T


def sample_bilinear(image: torch.Tensor, grid: torch.Tensor, *,
                    deterministic: bool | None = None) -> torch.Tensor:
    """Sample a ``(C, H, W)`` image at ``(A, B, 2)`` positions in [-1, 1] and return ``(C, A, B)``.

    This equals ``grid_sample`` in bilinear mode with border padding and ``align_corners=False``.
    """
    import torch.nn.functional as F

    if not _use_deterministic(image, deterministic):
        return F.grid_sample(image[None], grid[None], mode="bilinear", padding_mode="border",
                             align_corners=False)[0]
    height, width = image.shape[1:]
    x = (((grid[..., 0] + 1) * width - 1) / 2).clamp(0, width - 1)
    y = (((grid[..., 1] + 1) * height - 1) / 2).clamp(0, height - 1)
    left, top = x.floor(), y.floor()
    right, bottom = (left + 1).clamp(max=width - 1), (top + 1).clamp(max=height - 1)
    along_x, along_y = x - left, y - top
    texels = image.flatten(1)

    def read(row: torch.Tensor, column: torch.Tensor) -> torch.Tensor:
        return texels.index_select(1, (row * width + column).long().flatten()).reshape(
            -1, *grid.shape[:-1])

    upper = read(top, left) * (1 - along_x) + read(top, right) * along_x
    lower = read(bottom, left) * (1 - along_x) + read(bottom, right) * along_x
    return upper * (1 - along_y) + lower * along_y


__all__ = ['resize_images', 'sample_bilinear']
