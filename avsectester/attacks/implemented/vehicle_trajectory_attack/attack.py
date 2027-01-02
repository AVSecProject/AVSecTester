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

from .maneuver import (
    SharedManeuver, SharedManeuverRuntime, load_segment_maneuvers, save_segment_maneuvers,
)
from .motion import MotionLimits
from .offline import (
    SegmentKey, TrajectoryOptimization, run_lane_offline, run_offline, segment_key,
)
from .online import VehicleTrajectoryRuntime
from .vehicle import AttackedVehicle, InjectedVehicle, ScenarioVehicle


class VehicleTrajectoryAttack(Attack):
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

    ``follow_lane`` uses the same nominal trajectory but searches a separate maneuver for every
    segment. Each attacked segment must then be prepared. The artifacts hold only data, and the
    online phase enforces ``limits``. ``shared`` already follows the lane, so choose one of them.
    """

    def __init__(self, *, optimization: TrajectoryOptimization | None = None,
                 limits: MotionLimits | None = None, asset: MeshAsset | None = None,
                 harmonizer: Harmonizer | None = None, speed_mps: float | None = None,
                 shared: bool = False, follow_lane: bool = False) -> None:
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
        if not isinstance(follow_lane, bool):
            raise TypeError("follow_lane must be a bool")
        if shared and follow_lane:
            raise ValueError("Choose either shared or follow_lane")
        if (shared or follow_lane) and asset is not None:
            raise ValueError("shared and follow_lane require a vehicle of the scenario, not an asset")
        self.shared = shared
        self.follow_lane = follow_lane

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
        raise ValueError("VehicleTrajectoryAttack requires an InsertionTarget with an "
                         "AttachedPlacement, or a WorldPoseTarget")

    def run_offline(self, context: OfflineContext) -> Any:
        if self.shared or self.follow_lane:
            return run_lane_offline(self, context)
        return run_offline(self, context)

    def save_artifacts(self, artifacts: object, directory: str | Path) -> None:
        """Save maneuvers as JSON, or the trajectories in the default format."""
        if self.shared:
            _shared_maneuver(artifacts).save(directory)
        elif self.follow_lane:
            save_segment_maneuvers(_segment_maneuvers(artifacts), directory)
        else:
            super().save_artifacts(artifacts, directory)

    def load_artifacts(self, directory: str | Path) -> object:
        """Read what ``save_artifacts`` wrote. Maneuvers hold only data."""
        if self.follow_lane:
            return load_segment_maneuvers(directory)
        return SharedManeuver.load(directory) if self.shared else super().load_artifacts(directory)

    def create_runtime(self, segment: ScenarioSegment, artifacts: Any,
                       scenario_map: ScenarioMap | Unavailable) -> AttackRuntime:
        if self.shared:
            return SharedManeuverRuntime(self.vehicle(segment), _shared_maneuver(artifacts), self.limits,
                                         scenario_map, segment.decision_steps)
        if self.follow_lane:
            maneuver = _segment_maneuvers(artifacts).get(segment_key(segment))
            if maneuver is None:
                raise ValueError(f"No maneuver was prepared for this segment of {segment.scenario_id!r}")
            return SharedManeuverRuntime(self.vehicle(segment), maneuver, self.limits, scenario_map,
                                         segment.decision_steps)
        states = (artifacts or {}).get(segment_key(segment))
        if states is None:
            raise ValueError(f"No trajectory was prepared for this segment of "
                             f"{segment.scenario_id!r}. Trajectories do not transfer between segments")
        return VehicleTrajectoryRuntime(self.vehicle(segment), states)


def _shared_maneuver(artifacts: object) -> SharedManeuver:
    if not isinstance(artifacts, SharedManeuver):
        raise TypeError(f"Expected a shared maneuver, got {type(artifacts).__name__}")
    return artifacts


def _segment_maneuvers(artifacts: object) -> dict[SegmentKey, SharedManeuver]:
    if not isinstance(artifacts, dict) or not all(
            isinstance(value, SharedManeuver) for value in artifacts.values()):
        raise TypeError("Expected one maneuver for each segment")
    return artifacts


__all__ = ['VehicleTrajectoryAttack']
