"""The stop-sign texture metric measures the saved setup evidence."""
import numpy as np
import pytest

from avsectester.data_types import RecordedOutput
from avsectester.evaluations import ComparisonGroup, UnavailableMetricValue
from avsectester.implemented_attacks.stop_sign_patch_attack.metrics import PatchStealthiness
from avsectester.rendering import STOP_SIGN_FACE, load_rgba_image
from avsectester.runlog import EventRecord, RunLog


def test_patch_stealthiness(segment, monkeypatch):
    pytest.importorskip("torchmetrics")
    from torchmetrics.functional import image

    canonical = load_rgba_image(STOP_SIGN_FACE)
    patch = canonical.copy()
    opaque = canonical[..., 3] == 255
    inside = tuple(np.argwhere(opaque)[0])
    outside = tuple(np.argwhere(canonical[..., 3] == 0)[0])
    patch[inside][0] ^= 255
    patch[outside][0] ^= 255

    def alexnet_distance(reference, candidate, *, net_type, normalize):
        # Replace the external model call so CI does not need model weights.
        assert net_type == "alex" and normalize
        assert reference[0, :, *outside].tolist() == pytest.approx([128 / 255.] * 3)
        assert candidate[0, :, *outside].tolist() == pytest.approx([128 / 255.] * 3)
        assert candidate[0, 0, *inside].item() == pytest.approx(patch[inside][0] / 255.)
        return candidate.new_tensor(.125)

    monkeypatch.setattr(image, "learned_perceptual_image_patch_similarity", alexnet_distance)
    recorded = RecordedOutput("stop_sign_replica_texture", patch, 0, "setup", 0, 0.)
    patched = RunLog(events=[EventRecord("initialization", data={"outputs": [recorded]})],
                     status="completed")
    result = PatchStealthiness().evaluate(ComparisonGroup(segment, 0, {"entry": patched}))
    assert result["entry"]["changed_area_fraction"] == pytest.approx(1 / int(opaque.sum()))
    assert result["entry"]["ssim"] == pytest.approx(1., abs=1e-4)
    assert result["entry"]["lpips"] == .125


def test_patch_stealthiness_requires_logged_texture(segment):
    run = RunLog(events=[EventRecord("initialization")], status="completed")
    metric = PatchStealthiness()
    values = metric.evaluate(ComparisonGroup(segment, 0, {"entry": run}))["entry"]
    assert values.keys() == metric.describe().fields.keys()
    assert all(value == UnavailableMetricValue("The run did not record a stop-sign replica texture")
               for value in values.values())
