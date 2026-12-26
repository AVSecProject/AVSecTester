"""Deploy the host-tracked patch by compositing it into the selected camera each step."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from avsectester.attacks.insertion import InsertionAttackAction
from avsectester.attacks.insertion.placement import AttachedPlacement
from avsectester.attacks.runtime import AttackAction, AttackRuntime, OnlineContext


class VehicleHidingPatchRuntime(AttackRuntime):
    """Composite one rear patch, tracking the host vehicle through ``resolve_insertion`` each step."""

    def __init__(self, attack, texture: np.ndarray, placement: AttachedPlacement) -> None:
        self.attack = attack
        self.texture = texture
        self.insertion = attack.insertion(texture, placement=placement)

    def step(self, context: OnlineContext) -> Sequence[AttackAction]:
        return (InsertionAttackAction(self.attack.sensor, self.insertion,
                                      active_for_us=context.decision_period_us),)


__all__ = ["VehicleHidingPatchRuntime"]
