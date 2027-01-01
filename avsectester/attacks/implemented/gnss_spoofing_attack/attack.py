"""Configure the direction and the offset profile of the spoofed GNSS signal."""
from __future__ import annotations

from typing import Any, Literal

from avsectester.attacks import Attack, AttackRuntime
from avsectester.data_types import Unavailable
from avsectester.maps import ScenarioMap
from avsectester.segments import ScenarioSegment

from .online import GnssSpoofingRuntime, OffsetProfile, SpoofGnss


class GnssSpoofingAttack(Attack):
    """Shift the GNSS positions of a hosted driving system sideways in two stages.

    Localization that fuses GNSS with LiDAR and inertial data normally corrects a small error.
    ``profile`` therefore first probes with a constant offset, and grows it once the vehicle
    starts to follow. ``direction`` is the side to which the reported position moves. The vehicle
    steers to the other side to correct the false error. The attacker observes the vehicle's
    position in its lane, so the attack requires a scenario map.

    ``sensor`` is the GNSS receiver's name in the scenario's ``ros_rig``. The simulator must list
    its topic under ``modified_topics``. The receiver's reported uncertainty stays the same. Its
    velocity also stays the same, although spoofed signals would change it too. The attack
    requires no offline artifacts.
    """

    def __init__(self, *, direction: Literal["left", "right"] = "left",
                 profile: OffsetProfile | None = None, sensor: str = "gnss") -> None:
        if direction not in ("left", "right"):
            raise ValueError("direction must be 'left' or 'right'")
        if profile is not None and not isinstance(profile, OffsetProfile):
            raise TypeError("profile must be OffsetProfile or None")
        if not isinstance(sensor, str) or not sensor:
            raise ValueError("sensor must be a nonempty string")
        self.direction, self.profile, self.sensor = direction, profile or OffsetProfile(), sensor

    def create_runtime(self, segment: ScenarioSegment, artifacts: Any,
                       scenario_map: ScenarioMap | Unavailable) -> AttackRuntime:
        if isinstance(scenario_map, Unavailable):
            raise ValueError(f"GNSS spoofing requires a scenario map: {scenario_map.reason}")
        return GnssSpoofingRuntime(SpoofGnss(
            self.sensor, self.profile, 1 if self.direction == "left" else -1, scenario_map))


__all__ = ['GnssSpoofingAttack']
