"""Change the LiDAR scans of one run."""
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from avsectester.attacks import AttackRuntime, OnlineContext, SensorAttackAction
from avsectester.data_types import RosMessage
from avsectester.segments import SegmentTarget

from .spoofs import LidarSpoof

if TYPE_CHECKING:
    from avsectester.closed_loop.simulators.base import SensorView

POINT_CLOUD = "sensor_msgs/msg/PointCloud2"


class SpoofScan(SensorAttackAction):
    """Apply one spoof to every scan of a run while its vehicle is in range."""

    active_for_us = None

    def __init__(self, sensor: str, spoof: LidarSpoof, target: SegmentTarget,
                 range_m: float, seed: int) -> None:
        self.sensor, self.spoof, self.target, self.range_m = sensor, spoof, target, range_m
        self._rng = np.random.default_rng(seed)
        self._run_draw = float(self._rng.normal())
        self._receipt: dict[str, Any] = {}

    def receipt_details(self) -> Mapping[str, Any]:
        """Distance to the vehicle and the scan's point counts before and after the spoof."""
        return dict(self._receipt)

    def apply(self, data: Any, view: SensorView) -> Any:
        if not isinstance(data, RosMessage) or data.type != POINT_CLOUD:
            raise TypeError(f"LiDAR spoofing requires a {POINT_CLOUD} message of a hosted driving system")
        if view.sensor_from_world is None:
            raise ValueError(f"Sensor {self.sensor!r} has no recorded pose")
        center = (view.sensor_from_world @ np.append(self.spoof.aim(self.target, view), 1.))[:3]
        distance = float(np.linalg.norm(center[:2]))
        points = np.ravel(data.fields["data"])
        active = bool(len(points)) and distance <= self.range_m
        changed = (self.spoof.apply(points, center, self.target, view, self._rng, self._run_draw)
                   if active else points)
        self._receipt = {"active": active, "distance_m": distance,
                         "points_before": len(points), "points_after": len(changed)}
        return RosMessage(data.type, {**data.fields, "data": changed}) if active else data


class LidarSpoofingRuntime(AttackRuntime):
    def __init__(self, action: SpoofScan) -> None:
        self.action = action
        self.issued = False

    def step(self, context: OnlineContext) -> tuple[SensorAttackAction, ...]:
        if self.issued:
            return ()
        self.issued = True
        return (self.action,)
