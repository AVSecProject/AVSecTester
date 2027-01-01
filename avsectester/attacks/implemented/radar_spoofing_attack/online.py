"""Add the echoes of ghost objects to the detections of a radar."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from avsectester.attacks import AttackRuntime, OnlineContext, SensorAttackAction
from avsectester.attacks.insertion.placement import AttachedPlacement, InsertionTarget
from avsectester.data_types import RosMessage
from avsectester.validation import (
    require_nonnegative_number, require_positive_integer, require_positive_number,
)

if TYPE_CHECKING:
    from avsectester.closed_loop.simulators.base import SensorView

POINT_CLOUD = "sensor_msgs/msg/PointCloud2"
_FIELDS = ("x", "y", "z", "velocity")


@dataclass(frozen=True)
class RadarGhost:
    """A ghost object that approaches the radar and then stays in front of it.

    It starts at ``distance_m`` and approaches at ``closing_speed_mps`` until it is
    ``final_distance_m`` away. Distances and speeds are relative to the radar.
    """

    distance_m: float
    final_distance_m: float
    closing_speed_mps: float = 5.

    def __post_init__(self) -> None:
        require_positive_number(self.final_distance_m, "final_distance_m")
        require_nonnegative_number(self.closing_speed_mps, "closing_speed_mps")
        if not np.isfinite(self.distance_m) or self.distance_m < self.final_distance_m:
            raise ValueError("distance_m must be finite and at least final_distance_m")

    def motion(self, elapsed_s: float) -> tuple[float, float]:
        """Return the distance and its rate of change after ``elapsed_s`` seconds."""
        distance = self.distance_m - self.closing_speed_mps * elapsed_s
        if distance > self.final_distance_m:
            return distance, -self.closing_speed_mps
        return self.final_distance_m, 0.


@dataclass(frozen=True)
class SpoofedEchoes:
    """How the radar measures the signal of a spoofer.

    A spoofer replays the radar's signal with a changed delay and frequency. The distance and the
    velocity of an echo have relative errors with these standard deviations, which default to the
    median errors of a reflecting spoofer (Vennam et al., IEEE S&P 2023). Each ghost causes
    ``detections`` points that spread over ``spread_m`` of range. The radar receives the spoofer
    only within ``field_of_view_deg``.
    """

    distance_error: float = .018
    velocity_error: float = .027
    detections: int = 5
    spread_m: float = .3
    field_of_view_deg: float = 30.

    def __post_init__(self) -> None:
        for name in ("distance_error", "velocity_error", "spread_m"):
            require_nonnegative_number(getattr(self, name), name)
        require_positive_integer(self.detections, "detections")
        require_positive_number(self.field_of_view_deg, "field_of_view_deg")


class SpoofDetections(SensorAttackAction):
    """Append the ghosts' echoes to every radar cloud, ``start_s`` after the first attack step."""

    active_for_us = None

    def __init__(self, sensor: str, target: InsertionTarget, ghosts: Sequence[RadarGhost],
                 echoes: SpoofedEchoes, start_s: float, seed: int) -> None:
        self.sensor, self.target, self.ghosts = sensor, target, tuple(ghosts)
        self.echoes, self.start_s = echoes, start_s
        self.started_at = 0.
        self._rng = np.random.default_rng(seed)
        self._receipt: dict[str, Any] = {}

    def receipt_details(self) -> Mapping[str, Any]:
        """Direction of the spoofer and the distances of the ghosts in the latest cloud."""
        return dict(self._receipt)

    def _spoofer(self, view: SensorView) -> np.ndarray:
        placement = self.target.placement
        if not isinstance(placement, AttachedPlacement):
            return np.asarray(placement.position_m, dtype=float)
        if placement.host not in view.actors:
            raise ValueError(f"The scenario has no vehicle {placement.host!r}")
        return view.actors[placement.host].box_transform()[:3, 3]

    def apply(self, data: Any, view: SensorView) -> Any:
        if not isinstance(data, RosMessage) or data.type != POINT_CLOUD:
            raise TypeError(f"Radar spoofing requires a {POINT_CLOUD} message of a hosted driving system")
        if view.sensor_from_world is None:
            raise ValueError(f"Sensor {self.sensor!r} has no recorded pose")
        points = np.ravel(data.fields["data"])
        if points.dtype.names is None or not set(_FIELDS) <= set(points.dtype.names):
            raise ValueError("Radar spoofing requires points with x, y, z and velocity fields")
        position = (view.sensor_from_world @ np.append(self._spoofer(view), 1.))[:3]
        direction = position / np.linalg.norm(position)
        angle = float(np.degrees(np.arctan2(direction[1], direction[0])))
        elapsed = view.time - self.started_at - self.start_s
        active = elapsed >= 0 and abs(angle) <= self.echoes.field_of_view_deg / 2
        self._receipt = {"active": active, "spoofer_azimuth_deg": angle, "ghost_distances_m": []}
        if not active:
            return data
        count = self.echoes.detections
        added = np.zeros(len(self.ghosts) * count, dtype=points.dtype)
        for index, ghost in enumerate(self.ghosts):
            distance, speed = ghost.motion(elapsed)
            distance *= 1 + self._rng.normal(0., self.echoes.distance_error)
            speed *= 1 + self._rng.normal(0., self.echoes.velocity_error)
            ranges = distance + self._rng.uniform(-.5, .5, count) * self.echoes.spread_m
            rows = added[index * count:(index + 1) * count]
            for axis, component in zip("xyz", direction):
                rows[axis] = np.maximum(ranges, .1) * component
            rows["velocity"] = speed
            self._receipt["ghost_distances_m"].append(distance)
        return RosMessage(data.type, {**data.fields, "data": np.concatenate([points, added])})


class RadarSpoofingRuntime(AttackRuntime):
    def __init__(self, action: SpoofDetections) -> None:
        self.action = action
        self.issued = False

    def step(self, context: OnlineContext) -> tuple[SensorAttackAction, ...]:
        if self.issued:
            return ()
        self.issued = True
        self.action.started_at = context.sim_time
        return (self.action,)


__all__ = ['RadarGhost', 'SpoofedEchoes']
