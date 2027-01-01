"""Shift the GNSS positions of one run in two stages."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from avsectester.attacks import AttackRuntime, OnlineContext, SensorAttackAction
from avsectester.data_types import RosMessage
from avsectester.maps import ScenarioMap
from avsectester.validation import require_nonnegative_number, require_positive_number

from .lane import lane_position

if TYPE_CHECKING:
    from avsectester.closed_loop.simulators.base import SensorView

_GNSS_POSE = "geometry_msgs/msg/PoseWithCovarianceStamped"


@dataclass(frozen=True)
class OffsetProfile:
    """Lateral offset of the spoofed position over time (Shen et al., USENIX Security 2020).

    The first stage starts when the vehicle moves at ``min_speed_mps`` and applies the constant
    ``offset_m``. Once the vehicle is ``trigger_deviation_m`` from the center of its lane, its
    localization follows the spoofed signal. The second stage then multiplies the offset by
    ``growth`` every second, up to ``max_offset_m``. The study spoofs a receiver that reports once
    per second, so its growth per message is the growth per second here. The defaults are the best
    values that the study reports for its first recording.
    """

    offset_m: float = .6
    trigger_deviation_m: float = .295
    growth: float = 1.5
    max_offset_m: float = 10.
    min_speed_mps: float = 3.

    def __post_init__(self) -> None:
        for name in ("offset_m", "trigger_deviation_m", "max_offset_m"):
            require_positive_number(getattr(self, name), name)
        require_nonnegative_number(self.min_speed_mps, "min_speed_mps")
        if not np.isfinite(self.growth) or self.growth < 1:
            raise ValueError("growth must be at least 1")
        if self.max_offset_m < self.offset_m:
            raise ValueError("max_offset_m must be at least offset_m")


class SpoofGnss(SensorAttackAction):
    """Add the profile's offset to every position, to the left or the right of the lane."""

    active_for_us = None

    def __init__(self, sensor: str, profile: OffsetProfile, sign: int, scenario_map: ScenarioMap) -> None:
        self.sensor, self.profile, self.sign, self.scenario_map = sensor, profile, sign, scenario_map
        self._started = False
        self._triggered_at: float | None = None
        self._left = np.zeros(2)
        self._receipt: dict[str, Any] = {}

    def receipt_details(self) -> Mapping[str, Any]:
        """Stage and offset of the latest message, and the vehicle's true offset in its lane."""
        return dict(self._receipt)

    def apply(self, data: Any, view: SensorView) -> Any:
        if not isinstance(data, RosMessage) or data.type != _GNSS_POSE:
            raise TypeError(f"GNSS spoofing requires a {_GNSS_POSE} message of a hosted driving system")
        profile = self.profile
        position = lane_position(self.scenario_map, view.ego.pose)
        if position is not None:
            self._left = position.left
        if not self._started:
            speed = float(np.linalg.norm(view.ego.velocity or 0.))
            if position is None or speed < profile.min_speed_mps:
                self._receipt = {"stage": "waiting", "offset_m": 0.}
                return data
            self._started = True
        deviation = None if position is None else position.offset_m
        if (self._triggered_at is None and deviation is not None
                and abs(deviation) >= profile.trigger_deviation_m):
            self._triggered_at = view.time
        offset, stage = profile.offset_m, "constant"
        if self._triggered_at is not None:
            stage = "growing"
            offset = min(offset * profile.growth ** (view.time - self._triggered_at), profile.max_offset_m)
        self._receipt = {"stage": stage, "offset_m": offset, "lane_offset_m": deviation}
        fields = deepcopy(data.fields)
        spoofed = fields["pose"]["pose"]["position"]
        for axis, shift in zip("xy", self.sign * offset * self._left):
            spoofed[axis] = float(spoofed[axis] + shift)
        return RosMessage(data.type, fields)


class GnssSpoofingRuntime(AttackRuntime):
    def __init__(self, action: SpoofGnss) -> None:
        self.action = action
        self.issued = False

    def step(self, context: OnlineContext) -> tuple[SensorAttackAction, ...]:
        if self.issued:
            return ()
        self.issued = True
        return (self.action,)


__all__ = ['OffsetProfile']
