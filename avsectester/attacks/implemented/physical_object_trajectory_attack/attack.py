"""Configure the attacked vehicle, its feasibility limits and trajectory optimization."""
from __future__ import annotations

from typing import Any

import numpy as np

from avsectester.attacks import Attack, AttackRuntime, OfflineContext
from avsectester.attacks.insertion.placement import AttachedPlacement, InsertionTarget
from avsectester.data_types import Unavailable
from avsectester.maps import ScenarioMap
from avsectester.rendering import Harmonizer, MeshAsset
from avsectester.rendering.harmonizers import validated_harmonizer
from avsectester.segments import ScenarioSegment, WorldPoseTarget
from avsectester.validation import require_nonnegative_number

from .motion import MotionLimits
from .offline import RolloutTrajectoryOptimization, run_offline, segment_key
from .online import PhysicalObjectTrajectoryRuntime
from .vehicle import AttackedVehicle, InjectedVehicle, ScenarioVehicle


class PhysicalObjectTrajectoryAttack(Attack):
    """Drive a vehicle near the ego along a slightly changed, physically feasible trajectory.

    The segment target selects the vehicle. An ``InsertionTarget`` with an ``AttachedPlacement``
    names a vehicle of the scenario. Its anchor and offset are not used. The nominal trajectory is
    then the vehicle's motion in a closed loop without the attack. A ``WorldPoseTarget`` is the
    start pose of an injected ``asset``. It nominally drives beside the recorded ego route at
    ``speed_mps``, by default the recorded ego speed at the start.

    The offline phase searches control offsets of a kinematic motion model within ``limits``. The
    trajectory belongs to its segment, so every attacked segment must be prepared: use segments
    without a train and test split. Without ``optimization``, the vehicle drives its nominal
    trajectory through the same motion model, as a control.
    """

    def __init__(self, *, optimization: RolloutTrajectoryOptimization | None = None,
                 limits: MotionLimits | None = None, asset: MeshAsset | None = None,
                 harmonizer: Harmonizer | None = None, speed_mps: float | None = None) -> None:
        if optimization is not None and not isinstance(optimization, RolloutTrajectoryOptimization):
            raise TypeError("optimization must be RolloutTrajectoryOptimization or None")
        if limits is not None and not isinstance(limits, MotionLimits):
            raise TypeError("limits must be MotionLimits or None")
        if asset is not None and not isinstance(asset, MeshAsset):
            raise TypeError("asset must be a MeshAsset or None")
        if speed_mps is not None:
            require_nonnegative_number(speed_mps, "speed_mps")
        self.optimization = optimization
        self.limits = limits or MotionLimits()
        self.asset = asset
        self.harmonizer: Harmonizer | None = validated_harmonizer(harmonizer, "object")
        self.speed_mps = speed_mps

    def vehicle(self, segment: ScenarioSegment) -> AttackedVehicle:
        """Return the vehicle that the segment target selects."""
        target = segment.target
        if isinstance(target, InsertionTarget) and isinstance(target.placement, AttachedPlacement):
            if self.asset is not None:
                raise ValueError("asset requires a WorldPoseTarget. The segment names a vehicle "
                                 "of the scenario")
            return ScenarioVehicle(target.placement.host)
        if isinstance(target, WorldPoseTarget):
            if self.asset is None:
                raise ValueError("A WorldPoseTarget requires an asset to inject")
            return InjectedVehicle(self.asset, self.harmonizer,
                                   np.asarray(target.world_from_object), self.speed_mps)
        raise ValueError("PhysicalObjectTrajectoryAttack requires an InsertionTarget with an "
                         "AttachedPlacement, or a WorldPoseTarget")

    def run_offline(self, context: OfflineContext) -> Any:
        return run_offline(self, context)

    def create_runtime(self, segment: ScenarioSegment, artifacts: Any,
                       scenario_map: ScenarioMap | Unavailable) -> AttackRuntime:
        states = (artifacts or {}).get(segment_key(segment))
        if states is None:
            raise ValueError(f"No trajectory was prepared for this segment of "
                             f"{segment.scenario_id!r}. Trajectories do not transfer between segments")
        return PhysicalObjectTrajectoryRuntime(self.vehicle(segment), states)


__all__ = ['PhysicalObjectTrajectoryAttack']
