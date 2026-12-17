"""Compare RGB images using structural and learned perceptual similarity."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from torch import Tensor


def _validate_pair(reference: np.ndarray, candidate: np.ndarray, minimum_size: int) -> None:
    if (
        not isinstance(reference, np.ndarray) or not isinstance(candidate, np.ndarray)
        or reference.dtype != np.uint8 or candidate.dtype != np.uint8
        or reference.ndim != 3 or reference.shape[2] != 3 or reference.shape != candidate.shape
    ):
        raise ValueError("Expected two uint8 RGB images with the same shape")
    if min(reference.shape[:2]) < minimum_size:
        raise ValueError(f"Image height and width must each be at least {minimum_size} pixels")


def _image_tensor(image: np.ndarray, dtype: type[np.float32] | type[np.float64] = np.float32) -> Tensor:
    from torch import from_numpy

    normalized = np.ascontiguousarray(np.moveaxis(image, -1, 0), dtype=dtype) / 255.
    return from_numpy(normalized).unsqueeze(0)


def ssim(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Return TorchMetrics SSIM for two equal-sized uint8 RGB images.

    Height and width must each be at least six pixels. The data range is fixed to the
    full range of the normalized pixels. Requires the image-similarity extra.
    """
    _validate_pair(reference, candidate, 6)
    from torchmetrics.functional.image import structural_similarity_index_measure

    return float(structural_similarity_index_measure(
        _image_tensor(reference, np.float64), _image_tensor(candidate, np.float64), data_range=1.,
    ))


def lpips(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Return TorchMetrics LPIPS with pretrained AlexNet for equal-sized uint8 RGB images.

    Height and width must each be at least 31 pixels. Identical images have zero distance.
    Comparing different images requires the image-similarity extra and may download
    pretrained weights to the Torch cache on first use.
    """
    _validate_pair(reference, candidate, 31)
    if np.array_equal(reference, candidate):
        return 0.
    from torch import inference_mode
    from torchmetrics.functional.image import learned_perceptual_image_patch_similarity

    with inference_mode():
        return float(learned_perceptual_image_patch_similarity(
            _image_tensor(reference), _image_tensor(candidate), net_type="alex", normalize=True,
        ))


__all__ = ["ssim", "lpips"]
