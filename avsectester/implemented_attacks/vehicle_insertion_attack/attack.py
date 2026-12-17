"""Configure navigation-route placement and world insertion of a vehicle mesh."""
from __future__ import annotations

from typing import Any

from avsectester.attack import Attack, AttackRuntime
from avsectester.data_types import Unavailable
from avsectester.maps import ScenarioMap
from avsectester.rendering import Harmonizer, MeshAsset
from avsectester.segments import ScenarioSegment, WorldPoseTarget

from .online import VehicleInsertionAttackRuntime

class VehicleInsertionAttack(Attack):
    """Keep a vehicle mesh fixed at the world's segment target pose.

    The asset supplies its origin and dimensions. The attack requires no offline artifacts.
    """

    target_type = WorldPoseTarget

    def __init__(self, asset: MeshAsset, *, harmonizer: Harmonizer | None = None) -> None:
        if not isinstance(asset, MeshAsset):
            raise TypeError("asset must be a MeshAsset")
        if harmonizer is not None and not callable(harmonizer):
            raise TypeError("harmonizer must be callable or None")
        self.asset: MeshAsset = asset
        self.harmonizer: Harmonizer | None = harmonizer

    def create_runtime(self, segment: ScenarioSegment, artifacts: Any,
                       scenario_map: ScenarioMap | Unavailable) -> AttackRuntime:
        if not isinstance(segment.target, WorldPoseTarget):
            raise ValueError("VehicleInsertionAttack requires a WorldPoseTarget")
        return VehicleInsertionAttackRuntime(
            self.asset, segment.target.world_from_object, self.harmonizer)


__all__ = ['VehicleInsertionAttack']
