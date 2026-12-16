"""Online phase: composite the optimised lane patch into the camera frame each decision.

For the clean baseline (no artifacts) the runtime returns no actions. With an optimised patch it
returns one persistent ``SensorAttackAction`` that overwrites the patch's rectangle in the wide
camera image (the openpilot stack reprojects that frame into both openpilot cameras, so the patch is
seen consistently). The patch rectangle and texture are the attack's data-only artifacts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from avsectester.attack.runtime import AttackRuntime, SensorAttackAction


@dataclass
class LanePatchAction(SensorAttackAction):
    """Overwrite the patch rectangle of the wide-camera image with the optimised texture."""

    sensor: str
    patch: np.ndarray                 # (ph, pw, 3) uint8 texture
    box: tuple                        # (x0, y0, x1, y1) fractions of (W, H)
    active_for_us: int | None = None  # persist for the whole run

    def apply(self, data: Any, view: Any) -> Any:
        if not isinstance(data, np.ndarray) or data.ndim != 3:
            raise TypeError("LanePatchAction expects an HxWx3 camera image")
        h, w = data.shape[:2]
        x0, y0, x1, y1 = self.box
        px0, py0, px1, py1 = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
        bw, bh = max(1, px1 - px0), max(1, py1 - py0)
        patch = _resize_nn(self.patch, bh, bw).astype(data.dtype)
        out = data.copy()
        out[py0:py0 + bh, px0:px0 + bw, :3] = patch[:, :, :3]
        return out

    def receipt_details(self):
        return {"box": list(self.box), "patch_shape": list(self.patch.shape)}


def _resize_nn(img: np.ndarray, h: int, w: int) -> np.ndarray:
    """Nearest-neighbour resize (no OpenCV dependency)."""
    ys = (np.linspace(0, img.shape[0] - 1, h)).round().astype(int)
    xs = (np.linspace(0, img.shape[1] - 1, w)).round().astype(int)
    return img[ys][:, xs]


class LaneShiftRuntime(AttackRuntime):
    """One run's deployment of the lane patch (or nothing, for the clean baseline)."""

    def __init__(self, attack, artifacts):
        self.attack = attack
        self.artifacts = artifacts

    def step(self, context):
        if self.artifacts is None:
            return ()
        patch = np.asarray(self.artifacts["patch"], dtype=np.uint8)
        return (LanePatchAction(sensor=self.artifacts.get("sensor", self.attack.camera_id
                                                           if hasattr(self.attack, "camera_id")
                                                           else "camera_front_wide_120fov"),
                                patch=patch, box=tuple(self.artifacts["box"])),)


__all__ = ["LaneShiftRuntime", "LanePatchAction"]
