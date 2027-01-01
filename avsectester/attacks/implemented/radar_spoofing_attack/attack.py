"""Configure the pattern of ghost objects that a radar spoofer injects."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from avsectester.attacks import Attack, AttackRuntime
from avsectester.data_types import Unavailable
from avsectester.maps import ScenarioMap
from avsectester.segments import ScenarioSegment
from avsectester.validation import require_nonnegative_number

from .online import RadarGhost, RadarSpoofingRuntime, SpoofTracks


class RadarSpoofingAttack(Attack):
    """Add ghost objects to the radar tracks of a hosted driving system.

    ``ghosts`` lists the injected objects, so several of them form a pattern. They appear
    ``start_s`` seconds into the scenario. ``sensor`` is the radar's name in the scenario's
    ``ros_rig``. The simulator must list ``/sensing/radar/front_center/objects_raw`` under
    ``modified_topics``. The real tracks stay unchanged, and the attack requires no offline
    artifacts.
    """

    def __init__(self, ghosts: Sequence[RadarGhost], *, sensor: str = "radar_front_center",
                 start_s: float = 0.) -> None:
        self.ghosts = tuple(ghosts)
        if not self.ghosts or not all(isinstance(ghost, RadarGhost) for ghost in self.ghosts):
            raise TypeError("ghosts must be a nonempty sequence of RadarGhost")
        if not isinstance(sensor, str) or not sensor:
            raise ValueError("sensor must be a nonempty string")
        require_nonnegative_number(start_s, "start_s")
        self.sensor, self.start_s = sensor, float(start_s)

    def create_runtime(self, segment: ScenarioSegment, artifacts: Any,
                       scenario_map: ScenarioMap | Unavailable) -> AttackRuntime:
        return RadarSpoofingRuntime(SpoofTracks(self.sensor, self.ghosts, self.start_s))


__all__ = ['RadarSpoofingAttack']
