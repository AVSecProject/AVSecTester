"""Configure the pattern of ghost objects that a radar spoofer injects."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from avsectester.attacks import Attack, AttackRuntime
from avsectester.attacks.insertion.placement import InsertionTarget
from avsectester.data_types import Unavailable
from avsectester.maps import ScenarioMap
from avsectester.segments import ScenarioSegment
from avsectester.validation import require_nonnegative_integer, require_nonnegative_number

from .online import RadarGhost, RadarSpoofingRuntime, SpoofDetections, SpoofedEchoes


class RadarSpoofingAttack(Attack):
    """Add ghost objects to the radar detections of a hosted driving system.

    ``ghosts`` lists the injected objects, so several of them form a pattern. They appear
    ``start_s`` seconds into the scenario. The segment's ``InsertionTarget`` places the spoofer: an
    ``AttachedPlacement`` on a vehicle of the scenario, or a ``WorldPlacement`` beside the road.
    All ghosts appear in the direction of the spoofer, because a radar measures the direction from
    which a signal arrives. ``echoes`` sets the accuracy of the spoofed signal.

    ``sensor`` is the radar's name in the scenario's ``ros_rig``. The simulator must list
    ``/sensing/radar/front_center/pointcloud_raw`` under ``modified_topics``. The real detections
    stay unchanged, and the attack requires no offline artifacts.
    """

    def __init__(self, ghosts: Sequence[RadarGhost], *, echoes: SpoofedEchoes | None = None,
                 sensor: str = "radar_front_center", start_s: float = 0., seed: int = 0) -> None:
        self.ghosts = tuple(ghosts)
        if not self.ghosts or not all(isinstance(ghost, RadarGhost) for ghost in self.ghosts):
            raise TypeError("ghosts must be a nonempty sequence of RadarGhost")
        if echoes is not None and not isinstance(echoes, SpoofedEchoes):
            raise TypeError("echoes must be SpoofedEchoes or None")
        if not isinstance(sensor, str) or not sensor:
            raise ValueError("sensor must be a nonempty string")
        require_nonnegative_number(start_s, "start_s")
        require_nonnegative_integer(seed, "seed")
        self.echoes = echoes or SpoofedEchoes()
        self.sensor, self.start_s, self.seed = sensor, float(start_s), seed

    def create_runtime(self, segment: ScenarioSegment, artifacts: Any,
                       scenario_map: ScenarioMap | Unavailable) -> AttackRuntime:
        if not isinstance(segment.target, InsertionTarget):
            raise ValueError("Radar spoofing requires an InsertionTarget that places the spoofer")
        return RadarSpoofingRuntime(SpoofDetections(
            self.sensor, segment.target, self.ghosts, self.echoes, self.start_s, self.seed))


__all__ = ['RadarSpoofingAttack']
