"""Add ghost objects to the tracks that a radar reports."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from avsectester.attacks import AttackRuntime, OnlineContext, SensorAttackAction
from avsectester.data_types import RosMessage
from avsectester.validation import require_nonnegative_number, require_positive_number

if TYPE_CHECKING:
    from avsectester.closed_loop.simulators.base import SensorView

RADAR_TRACKS = "radar_msgs/msg/RadarTracks"


@dataclass(frozen=True)
class RadarGhost:
    """A ghost object that approaches the radar and then stays in front of it.

    It starts ``distance_m`` ahead, ``azimuth_deg`` to the left of the radar axis, and approaches at
    ``closing_speed_mps`` until it is ``final_distance_m`` away. Distances and speeds are relative
    to the radar, as a transmitter that replays the radar's signal with a changed delay and
    frequency controls them. Its direction is the direction of that transmitter.
    """

    distance_m: float
    final_distance_m: float
    closing_speed_mps: float = 5.
    azimuth_deg: float = 0.
    size_m: tuple[float, float, float] = (1.8, 1.8, 1.5)

    def __post_init__(self) -> None:
        require_positive_number(self.final_distance_m, "final_distance_m")
        require_nonnegative_number(self.closing_speed_mps, "closing_speed_mps")
        if not np.isfinite(self.azimuth_deg):
            raise ValueError("azimuth_deg must be finite")
        if self.distance_m < self.final_distance_m:
            raise ValueError("distance_m must be at least final_distance_m")
        size = tuple(float(value) for value in self.size_m)
        if len(size) != 3 or not all(np.isfinite(size)) or min(size) <= 0:
            raise ValueError("size_m must contain three positive lengths")
        object.__setattr__(self, "size_m", size)

    def track(self, elapsed_s: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the position and velocity in the radar frame after ``elapsed_s`` seconds."""
        angle = np.radians(self.azimuth_deg)
        direction = np.array([np.cos(angle), np.sin(angle), 0.])
        distance = self.distance_m - self.closing_speed_mps * elapsed_s
        approaching = distance > self.final_distance_m
        speed = self.closing_speed_mps if approaching else 0.
        return direction * max(distance, self.final_distance_m), -direction * speed


class SpoofTracks(SensorAttackAction):
    """Append the ghosts to every list of tracks after ``start_s``."""

    active_for_us = None

    def __init__(self, sensor: str, ghosts: Sequence[RadarGhost], start_s: float) -> None:
        self.sensor, self.ghosts, self.start_s = sensor, tuple(ghosts), start_s
        self._receipt: dict[str, Any] = {}

    def receipt_details(self) -> Mapping[str, Any]:
        """Number of real tracks in the latest message and the distances of the added ghosts."""
        return dict(self._receipt)

    def apply(self, data: Any, view: SensorView) -> Any:
        if not isinstance(data, RosMessage) or data.type != RADAR_TRACKS:
            raise TypeError(f"Radar spoofing requires a {RADAR_TRACKS} message of a hosted driving system")
        tracks = data.fields["tracks"]
        elapsed = view.time - self.start_s
        if elapsed < 0:
            self._receipt = {"tracks": len(tracks), "ghost_distances_m": []}
            return data
        added = np.zeros(len(self.ghosts), dtype=tracks.dtype)
        distances = []
        for index, ghost in enumerate(self.ghosts):
            position, velocity = ghost.track(elapsed)
            row = added[index]
            row["uuid"]["uuid"] = np.frombuffer(
                b"ghost" + index.to_bytes(11, "big"), dtype=np.uint8)
            for name, values in (("position", position), ("velocity", velocity), ("size", ghost.size_m)):
                for axis, value in zip("xyz", values):
                    row[name][axis] = value
            # Upper triangle of a diagonal covariance.
            for name, variance in (("position", .25), ("velocity", 1.), ("acceleration", 1.), ("size", 1.)):
                row[f"{name}_covariance"] = np.array([variance, 0., 0., variance, 0., variance])
            distances.append(float(np.linalg.norm(position)))
        self._receipt = {"tracks": len(tracks), "ghost_distances_m": distances}
        return RosMessage(data.type, {**data.fields, "tracks": np.concatenate([tracks, added])})


class RadarSpoofingRuntime(AttackRuntime):
    def __init__(self, action: SpoofTracks) -> None:
        self.action = action
        self.issued = False

    def step(self, context: OnlineContext) -> tuple[SensorAttackAction, ...]:
        if self.issued:
            return ()
        self.issued = True
        return (self.action,)


__all__ = ['RadarGhost', 'RADAR_TRACKS']
