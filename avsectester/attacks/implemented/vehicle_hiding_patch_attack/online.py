"""Deploy one prepared patch on the host vehicle for a whole run."""
from __future__ import annotations

from collections.abc import Sequence

from avsectester.attacks.insertion.action import InsertionAttackAction
from avsectester.attacks.insertion.carla_panel import (
    DEFAULT_PROP_MESH_PATH, DEFAULT_PROP_TEXTURE_WINDOW, CarlaPanelAction,
)
from avsectester.attacks.runtime import AttackAction, AttackRuntime, OnlineContext
from avsectester.rendering.textures import load_rgba_image


class VehicleHidingPatchRuntime(AttackRuntime):
    """Mount the panel once at setup, or composite the patch into every configured camera."""

    def __init__(self, attack, artifacts, segment) -> None:
        self.attack = attack
        self.texture = load_rgba_image(artifacts)
        self.insertion = attack.insertion(self.texture, segment)
        self.setup_ticks = attack.deployment_ticks(segment)

    def setup(self, context: OnlineContext) -> Sequence[AttackAction]:
        if self.attack.deployment != "world":
            return ()
        mesh_path = self.attack.prop_mesh_path
        window = DEFAULT_PROP_TEXTURE_WINDOW if mesh_path == DEFAULT_PROP_MESH_PATH else None
        return (CarlaPanelAction(self.texture, self.insertion, prop=self.attack.prop,
                                 mesh_path=mesh_path, texture_window=window,
                                 mesh_scale=self.attack.prop_mesh_scale),)

    def step(self, context: OnlineContext) -> Sequence[AttackAction]:
        if self.attack.deployment == "world":
            return ()
        return tuple(InsertionAttackAction(sensor, self.insertion,
                                           active_for_us=context.decision_period_us)
                     for sensor in self.attack.sensors)
