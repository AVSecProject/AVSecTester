"""Insert a selected lane patch into one closed loop run."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from avsectester.attacks.insertion import InsertObject
from avsectester.attacks.runtime import AttackRuntime, OnlineContext

from .assets import ROAD_PATCH_ID, road_patch_asset

if TYPE_CHECKING:
    from avsectester.segments import ScenarioSegment
    from .attack import LaneShiftPatchAttack


class LaneShiftRuntime(AttackRuntime):
    """Deploy one texture at the selected pose without counting it as an obstacle."""

    def __init__(
        self, attack: LaneShiftPatchAttack, segment: ScenarioSegment, artifacts: Any,
    ) -> None:
        self.attack = attack
        self.segment = segment
        self.artifacts = artifacts

    def setup(self, context: OnlineContext) -> Sequence[InsertObject]:
        if self.artifacts is None:
            return ()
        if not isinstance(self.artifacts, dict) or set(self.artifacts) != {"texture"}:
            raise ValueError("Lane patch artifacts must contain only the texture")
        texture = np.asarray(self.artifacts["texture"])
        asset = road_patch_asset(
            texture, length_m=self.attack.length_m, width_m=self.attack.width_m,
        )
        return (InsertObject(
            ROAD_PATCH_ID, asset, self.attack.patch_pose(self.segment),
            harmonizer=self.attack.harmonizer, obstacle=False,
        ),)
