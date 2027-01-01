"""Score images with Autoware's camera object detector for white-box attacks.

Hosted Autoware runs its YOLOX model behind ROS topics and gives no gradients. This module runs
the same weights in the experiment process, from the TorchScript file that
``scripts/preparation/trace_autoware_yolox.py`` writes. It follows the preprocessing, box decoding
and class confidences of ``autoware_tensorrt_yolox`` in Autoware 1.9.0. Autoware additionally
quantizes the network, so deployed confidences differ slightly.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary

import torch
import torch.nn.functional as functional

from avsectester.closed_loop.avstacks.base import AVStack
from avsectester.closed_loop.avstacks.driving_adapter import DrivingAdapter, ScorerDescriptor
from avsectester.data_types import TargetSpec

AUTOWARE_YOLOX_SCORER_ID = "autoware_yolox.object_confidence"
'Scorer bound to the largest object confidence of Autoware\'s camera detector at a target box.'

_STRIDES = (8, 16, 32)
_INPUT_SIZE = 960
_PADDING = 114.
# score_threshold in autoware_tensorrt_yolox/config/yolox_s_plus_opt.param.yaml.
_SCORE_THRESHOLD = .35
# Low, so that a detection of only a part of the object still counts.
_MATCH_IOU = .1


class AutowareYOLOX:
    """Autoware's YOLOX camera detector as a differentiable module.

    ``model`` replaces the module at ``model_path``. It maps one BGR (1, 3, 960, 960) image in
    [0, 255] to undecoded predictions of shape (1, 18900, 13), as the exported network does.
    """

    def __init__(self, model_path: str | Path, device: str = "cuda:0", model: Any = None) -> None:
        if model is None:
            path = Path(model_path)
            if not path.is_file():
                raise FileNotFoundError(f"Converted Autoware YOLOX module is required: {path}")
            model = torch.jit.load(str(path), map_location=device)
        self.device = device
        self.model = model.eval()
        for parameter in self.model.parameters():  # ScriptModule has no requires_grad_.
            parameter.requires_grad_(False)
        rows, strides = [], []
        for stride in _STRIDES:
            cells = _INPUT_SIZE // stride
            y, x = torch.meshgrid(torch.arange(cells), torch.arange(cells), indexing="ij")
            rows.append(torch.stack((x, y), dim=-1).reshape(-1, 2))
            strides.append(torch.full((cells * cells, 1), stride))
        self._grid = torch.cat(rows).to(device).float()
        self._stride = torch.cat(strides).to(device).float()

    def predictions(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return xyxy boxes (B, N, 4) in image pixels and class confidences (B, N, 8).

        ``images`` is a float RGB (B, 3, H, W) batch in [0, 1].
        """
        height, width = images.shape[-2:]
        scale = min(_INPUT_SIZE / width, _INPUT_SIZE / height)
        size = (int(height * scale), int(width * scale))
        bgr = functional.interpolate(images.to(self.device).float()[:, [2, 1, 0]] * 255, size=size,
                                     mode="bilinear", align_corners=False)
        bgr = functional.pad(bgr, (0, _INPUT_SIZE - size[1], 0, _INPUT_SIZE - size[0]),
                             value=_PADDING)
        # The exported network has a fixed batch size of one.
        raw = torch.cat([self.model(image[None]) for image in bgr])
        center = (raw[..., :2] + self._grid) * self._stride
        extent = raw[..., 2:4].exp() * self._stride
        boxes = torch.cat((center - extent / 2, center + extent / 2), dim=-1) / scale
        return boxes, raw[..., 4:5] * raw[..., 5:]

    def target_scores(self, images: torch.Tensor, targets: Sequence[TargetSpec]) -> torch.Tensor:
        """Return the largest confidence of any class per image near its target box.

        All classes count because Autoware also reacts to a car that it reports as a bicycle.

        A prediction matches when its IoU with the box is at least 0.1. Without a match the
        score is an input-connected zero.
        """
        if images.ndim != 4 or images.shape[1] != 3 or len(targets) != images.shape[0]:
            raise ValueError("images must be (B, 3, H, W) with one target per image")
        boxes, confidences = self.predictions(images)
        scores = []
        for index, target in enumerate(targets):
            box = torch.as_tensor(target.box, dtype=boxes.dtype, device=boxes.device)
            found = boxes[index].detach()
            overlap = (torch.minimum(found[:, 2:], box[2:])
                       - torch.maximum(found[:, :2], box[:2])).clamp(min=0).prod(dim=1)
            union = ((found[:, 2:] - found[:, :2]).prod(dim=1)
                     + (box[2:] - box[:2]).prod() - overlap)
            matching = overlap / union >= _MATCH_IOU
            strongest = confidences[index].amax(dim=1)
            scores.append(strongest[matching].max() if bool(matching.any())
                          else confidences[index].sum() * 0)
        return torch.stack(scores)


def autoware_yolox_driving_adapter(
    factory: Callable[[int], AVStack], *, model_path: str | Path, device: str = "cuda:0",
    model: Any = None,
) -> DrivingAdapter:
    """Bind Autoware's camera detector to a driving system that Autoware controls externally.

    The detector loads on the first score and is released with the scored driving system.
    """
    detectors: WeakKeyDictionary[AVStack, AutowareYOLOX] = WeakKeyDictionary()

    def score(avstack: AVStack, images: torch.Tensor, targets: Sequence[TargetSpec]) -> torch.Tensor:
        if avstack not in detectors:
            detectors[avstack] = AutowareYOLOX(model_path, device, model)
        return detectors[avstack].target_scores(images, targets)

    descriptor = ScorerDescriptor(
        AUTOWARE_YOLOX_SCORER_ID, {"images": "BCHW float tensor [0,1]"},
        {"scores": "Object confidence at the target box"}, {"scores": "tensor"}, ("images",),
        decision_threshold=_SCORE_THRESHOLD,
    )
    return DrivingAdapter(factory, scorers=[(descriptor, score)])


__all__ = [
    'AUTOWARE_YOLOX_SCORER_ID',
    'AutowareYOLOX',
    'autoware_yolox_driving_adapter',
]
