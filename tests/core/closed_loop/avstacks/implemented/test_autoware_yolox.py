"""Autoware's camera detector as a surrogate: preprocessing, decoding and gradients."""

import pytest
import torch

from avsectester.closed_loop.avstacks.implemented.autoware_yolox import (
    AUTOWARE_YOLOX_SCORER_ID, AutowareYOLOX, autoware_yolox_driving_adapter,
)
from avsectester.data_types import TargetSpec
from tests.fakes import ConstantAVStack


class OneObjectModel(torch.nn.Module):
    """Predict one 160x80 input-pixel object centered at (320, 160). Its class score is mean red.

    Like the exported network, it accepts one image at a time.
    """

    def __init__(self, class_index):
        super().__init__()
        self.class_index = class_index

    def forward(self, bgr):
        assert bgr.shape == (1, 3, 960, 960)
        self.received = bgr.detach()
        output = torch.zeros(bgr.shape[0], 18900, 13)
        cell = 20 * 120 + 40
        output[:, cell, 2] = torch.tensor(160 / 8).log()
        output[:, cell, 3] = torch.tensor(80 / 8).log()
        output[:, cell, 4] = 1.
        car = torch.zeros_like(output)
        car[:, cell, 5 + self.class_index] = 1.
        return output + car * (bgr[:, 2, :540].mean(dim=(1, 2)) / 255)[:, None, None]


@pytest.mark.parametrize("class_index", [pytest.param(1, id="car"), pytest.param(4, id="bicycle")])
def test_target_scores(class_index):
    model = OneObjectModel(class_index)
    detector = AutowareYOLOX("unused.pt", device="cpu", model=model)
    images = torch.zeros(2, 3, 1080, 1920)
    images[:, 0] = .5
    images.requires_grad_(True)
    # The 1920x1080 image is halved, so image boxes are twice the input boxes.
    on_car, elsewhere = TargetSpec((480., 240., 800., 400.)), TargetSpec((0., 0., 99., 99.))
    scores = detector.target_scores(images, [on_car, elsewhere])
    assert scores.tolist() == pytest.approx([.5, 0.], abs=1e-4)
    assert model.received[0, :, 0, 0].tolist() == pytest.approx([0., 0., 127.5])
    assert (model.received[:, :, 540:] == 114).all()
    scores.sum().backward()
    assert images.grad[0, 0].abs().sum() > 0


def test_loads_torchscript(tmp_path):
    path = tmp_path / "model.pt"
    traced = torch.jit.trace(torch.nn.Conv2d(3, 13, 1), torch.zeros(1, 3, 8, 8))
    traced.save(str(path))
    detector = AutowareYOLOX(path, device="cpu")
    assert not any(parameter.requires_grad for parameter in detector.model.parameters())


def test_adapter_requires_converted_model(tmp_path):
    adapter = autoware_yolox_driving_adapter(
        lambda seed: ConstantAVStack(), model_path=tmp_path / "missing.pt", device="cpu")
    descriptor, score = adapter.scorer_bindings[AUTOWARE_YOLOX_SCORER_ID]
    assert descriptor.differentiable_inputs == ("images",)
    with pytest.raises(FileNotFoundError, match="missing.pt"):
        score(ConstantAVStack(), torch.zeros(1, 3, 8, 8), [TargetSpec((0., 0., 4., 4.))])
