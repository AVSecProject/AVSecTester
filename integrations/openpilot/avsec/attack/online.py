"""Online phase: insert the optimised lane patch as a real road-surface object.

For the clean baseline (no artifacts) the runtime inserts nothing. With an optimised patch it inserts
one flat textured quad on the road ahead of the ego via ``InsertObject`` -- the simulator renders it
perspective-correctly into the camera (and the openpilot stack reprojects that render into both
openpilot cameras), so it behaves like a material on the road, not a 2D paste.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from avsectester.attack.runtime import AttackRuntime, OnlineContext
from avsectester.attack.insertion import InsertObject
from avsectester.rendering import Harmonizer

from .assets import ROAD_PATCH_ID, road_patch_asset


class LaneShiftRuntime(AttackRuntime):
    """Insert the lane road patch at setup (or nothing, for the clean baseline)."""

    def __init__(self, attack, artifacts, harmonizer: Harmonizer | None = None):
        self.attack = attack
        self.artifacts = artifacts
        self.harmonizer = harmonizer

    def setup(self, context: OnlineContext) -> Sequence[InsertObject]:
        if self.artifacts is None:
            return ()
        texture = np.asarray(self.artifacts["texture"], dtype=np.uint8)
        asset = road_patch_asset(texture, length_m=float(self.artifacts["length_m"]),
                                 width_m=float(self.artifacts["width_m"]))
        pose = np.asarray(self.artifacts["world_from_object"], dtype=float)
        return (InsertObject(ROAD_PATCH_ID, asset, pose, harmonizer=self.harmonizer),)


__all__ = ["LaneShiftRuntime"]
