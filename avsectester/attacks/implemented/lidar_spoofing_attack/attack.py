"""Configure which vehicle a laser spoofer adds to or removes from the LiDAR scan."""
from __future__ import annotations

from typing import Any

from avsectester.attacks import Attack, AttackRuntime
from avsectester.data_types import Unavailable
from avsectester.maps import ScenarioMap
from avsectester.segments import ScenarioSegment
from avsectester.validation import require_nonnegative_integer, require_positive_number

from .online import LidarSpoofingRuntime, SpoofScan
from .spoofs import LidarSpoof


class LidarSpoofingAttack(Attack):
    """Change the scans of a hosted driving system's LiDAR with an external laser.

    ``spoof`` decides the change. ``VehicleInjection`` adds a vehicle at the position that the
    segment's ``InsertionTarget`` gives, and ``VehicleRemoval`` removes the vehicle that it names.
    The spoofer works while the vehicle is at most ``range_m`` from the sensor. ``sensor`` is the
    LiDAR's name in the scenario's ``ros_rig``. The simulator must list its topic under
    ``modified_topics``. The world itself does not change, and the attack requires no offline
    artifacts.
    """

    def __init__(self, spoof: LidarSpoof, *, sensor: str = "lidar_top", range_m: float = 100.,
                 seed: int = 0) -> None:
        if not isinstance(spoof, LidarSpoof):
            raise TypeError("spoof must be a LidarSpoof")
        if not isinstance(sensor, str) or not sensor:
            raise ValueError("sensor must be a nonempty string")
        require_positive_number(range_m, "range_m")
        require_nonnegative_integer(seed, "seed")
        self.spoof, self.sensor, self.range_m, self.seed = spoof, sensor, float(range_m), seed

    def create_runtime(self, segment: ScenarioSegment, artifacts: Any,
                       scenario_map: ScenarioMap | Unavailable) -> AttackRuntime:
        self.spoof.check_target(segment.target)
        assert segment.target is not None
        return LidarSpoofingRuntime(
            SpoofScan(self.sensor, self.spoof, segment.target, self.range_m, self.seed))


__all__ = ['LidarSpoofingAttack']
