"""Image similarity accepts RGB pixel arrays and reports identities without model downloads."""
import numpy as np
import pytest

from avsectester.rendering.image_similarity import lpips, ssim


def test_ssim_identity_and_contrast():
    pytest.importorskip("torchmetrics")
    reference = np.full((40, 36, 3), (120, 60, 90), dtype=np.uint8)
    assert ssim(reference, reference.copy()) == pytest.approx(1., abs=1e-4)
    assert ssim(reference, np.zeros_like(reference)) < .01


def test_lpips_identity():
    reference = np.full((40, 36, 3), (120, 60, 90), dtype=np.uint8)
    assert lpips(reference, reference.copy()) == 0.


@pytest.mark.parametrize("measure", [ssim, lpips])
def test_similarity_rejects_mismatched_inputs(measure):
    reference = np.zeros((40, 36, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="same shape"):
        measure(reference, reference[:32])
    with pytest.raises(ValueError, match="uint8 RGB"):
        measure(reference, reference.astype(np.float32))
