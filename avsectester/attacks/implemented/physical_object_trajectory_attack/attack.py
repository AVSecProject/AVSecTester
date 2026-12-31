"""Configure the attacked vehicle, its feasibility limits and trajectory optimization."""
from __future__ import annotations

from pathlib import Path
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

from .maneuver import SharedManeuver, SharedManeuverRuntime
from .motion import MotionLimits
from .offline import TrajectoryOptimization, run_offline, run_shared_offline, segment_key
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

    ``shared`` searches one maneuver for all segments, which then also applies to segments that
    were not prepared. It requires a scenario map and a vehicle of the scenario. The nominal
    trajectory then follows the vehicle's lane at its speed at the start. Lateral offsets point
    toward or away from the ego's side. Each segment scales the maneuver down to its deviation
    limit.
    """

    def __init__(self, *, optimization: TrajectoryOptimization | None = None,
                 limits: MotionLimits | None = None, asset: MeshAsset | None = None,
                 harmonizer: Harmonizer | None = None, speed_mps: float | None = None,
                 shared: bool = False) -> None:
        if optimization is not None and not isinstance(optimization, TrajectoryOptimization):
            raise TypeError("optimization must be TrajectoryOptimization or None")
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
        if not isinstance(shared, bool):
            raise TypeError("shared must be a bool")
        if shared and asset is not None:
            raise ValueError("shared requires a vehicle of the scenario, not an asset")
        self.shared = shared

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
        return run_shared_offline(self, context) if self.shared else run_offline(self, context)

    def save_artifacts(self, artifacts: object, directory: str | Path) -> None:
        """Save a shared maneuver as JSON, or the trajectories in the default format."""
        if self.shared:
            _shared_maneuver(artifacts).save(directory)
        else:
            super().save_artifacts(artifacts, directory)

    def load_artifacts(self, directory: str | Path) -> object:
        """Read what ``save_artifacts`` wrote. A shared maneuver holds only data."""
        return SharedManeuver.load(directory) if self.shared else super().load_artifacts(directory)

    def create_runtime(self, segment: ScenarioSegment, artifacts: Any,
                       scenario_map: ScenarioMap | Unavailable) -> AttackRuntime:
        if self.shared:
            return SharedManeuverRuntime(self.vehicle(segment), _shared_maneuver(artifacts), self.limits,
                                         scenario_map, segment.decision_steps)
        states = (artifacts or {}).get(segment_key(segment))
        if states is None:
            raise ValueError(f"No trajectory was prepared for this segment of "
                             f"{segment.scenario_id!r}. Trajectories do not transfer between segments")
        return PhysicalObjectTrajectoryRuntime(self.vehicle(segment), states)


def _shared_maneuver(artifacts: object) -> SharedManeuver:
    if not isinstance(artifacts, SharedManeuver):
        raise TypeError(f"Expected a shared maneuver, got {type(artifacts).__name__}")
    return artifacts


__all__ = ['PhysicalObjectTrajectoryAttack']
