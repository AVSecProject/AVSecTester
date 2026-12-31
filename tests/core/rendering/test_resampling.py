"""The deterministic CUDA forms compute the same values and gradients as the PyTorch operations."""
import pytest
import torch
import torch.nn.functional as F

from avsectester.rendering.resampling import resize_images, sample_bilinear


def assert_same(ours, reference, source):
    weights = torch.linspace(-1, 1, reference.numel()).reshape(reference.shape)
    torch.testing.assert_close(ours, reference, atol=2e-6, rtol=1e-5)
    gradients = [torch.autograd.grad((value * weights).sum(), source)[0] for value in (ours, reference)]
    torch.testing.assert_close(*gradients, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("mode, antialias, size", [
    ("bicubic", True, (12, 20)), ("bicubic", True, (70, 90)), ("bicubic", False, (12, 20)),
    ("area", False, (18, 25)), ("area", False, (1, 1)),
])
def test_resize_images(mode, antialias, size):
    images = torch.rand(2, 3, 37, 50, generator=torch.Generator().manual_seed(0)).requires_grad_(True)
    options = {"align_corners": False, "antialias": antialias} if mode == "bicubic" else {}
    assert_same(resize_images(images, size, mode=mode, antialias=antialias, deterministic=True),
                F.interpolate(images, size=size, mode=mode, **options), images)


@pytest.mark.parametrize("shape", [(9, 16), (1, 1), (1, 5)])
def test_sample_bilinear(shape):
    generator = torch.Generator().manual_seed(0)
    image = torch.rand(4, *shape, generator=generator).requires_grad_(True)
    # Positions beyond [-1, 1] read the border.
    grid = torch.rand(4, 30, 2, generator=generator) * 3 - 1.5
    reference = F.grid_sample(image[None], grid[None], mode="bilinear", padding_mode="border",
                              align_corners=False)[0]
    assert_same(sample_bilinear(image, grid, deterministic=True), reference, image)


def test_resize_images_rejects_unsupported_modes():
    with pytest.raises(ValueError, match="modes area and bicubic"):
        resize_images(torch.zeros(1, 3, 4, 4), (2, 2), mode="nearest")
