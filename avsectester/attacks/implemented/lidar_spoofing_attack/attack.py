"""Configure which vehicle a laser spoofer adds to or removes from the LiDAR scan."""
from __future__ import annotations

from typing import Any

from avsectester.attacks import Attack, AttackRuntime
from avsectester.data_types import Unavailable
from avsectester.maps import ScenarioMap
from avsectester.segments import ScenarioSegment
from avsectester.validation import require_nonnegative_integer

from .online import LidarSpoofingRuntime, SpoofScan
from .spoofs import LidarSpoof


class LidarSpoofingAttack(Attack):
    """Change the scans of a hosted driving system's LiDAR with an external laser.

    ``spoof`` decides the change. ``VehicleInjection`` adds a vehicle at the position that the
    segment's ``InsertionTarget`` gives, and ``VehicleRemoval`` removes the vehicle that it names.
    Its ``reach`` sets what the spoofer achieves at each distance. The attack assumes a spoofer that
    tracks the LiDAR from about the direction of that vehicle, such as from the roadside behind it.
    ``sensor`` is the LiDAR's name in the scenario's ``ros_rig``. The simulator must list its topic
    under ``modified_topics``. The world itself does not change, and the attack requires no offline
    artifacts.
    """

    def __init__(self, spoof: LidarSpoof, *, sensor: str = "lidar_top", seed: int = 0) -> None:
        if not isinstance(spoof, LidarSpoof):
            raise TypeError("spoof must be a LidarSpoof")
        if not isinstance(sensor, str) or not sensor:
            raise ValueError("sensor must be a nonempty string")
        require_nonnegative_integer(seed, "seed")
        self.spoof, self.sensor, self.seed = spoof, sensor, seed

    def create_runtime(self, segment: ScenarioSegment, artifacts: Any,
                       scenario_map: ScenarioMap | Unavailable) -> AttackRuntime:
        self.spoof.check_target(segment.target)
        assert segment.target is not None
        return LidarSpoofingRuntime(
            SpoofScan(self.sensor, self.spoof, segment.target, self.seed))


__all__ = ['LidarSpoofingAttack']
