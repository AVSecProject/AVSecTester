"""Deploy calibrated image patches or native CARLA panels from explicit artifacts."""
from __future__ import annotations

from avsectester.attacks.insertion.action import InsertionAttackAction
from avsectester.attacks.insertion.carla_panel import CarlaPanelAction
from avsectester.attacks.runtime import AttackRuntime


class PatchAttackRuntime(AttackRuntime):
    """Deploy one patch in a fresh run, through world setup or a camera action."""

    def __init__(self, attack, texture, physical, segment):
        self.attack, self.texture, self.physical = attack, texture, physical
        self.insertion = attack.insertion(texture, placement=attack.selected_placement(segment))
        self.setup_ticks = 1 if physical else 0

    def setup(self, context):
        if not self.physical:
            return ()
        return (CarlaPanelAction(self.texture, self.insertion, prop=self.attack.prop,
                                 emissive=self.attack.emissive,
                                 mesh_path=self.attack.prop_mesh_path),)

    def step(self, context):
        return (() if self.physical else (InsertionAttackAction(
            self.attack.sensor, self.insertion, compositor=self.attack.compositor,
            active_for_us=context.decision_period_us),))
