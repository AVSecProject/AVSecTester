"""What a laser spoofer changes in one LiDAR scan: an added or a removed vehicle."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np

from avsectester.attacks.insertion.placement import AttachedPlacement, InsertionTarget, WorldPlacement
from avsectester.geometry import make_pose, rotation_matrix
from avsectester.geometry.mesh import MeshRaycaster
from avsectester.rendering import MeshAsset
from avsectester.segments import SegmentTarget
from avsectester.validation import require_nonnegative_number, require_positive_number

from .scan import FiringGrid, azimuths, coordinates, elevations, within_window

if TYPE_CHECKING:
    from avsectester.closed_loop.simulators.base import SensorView

_LIGHT_SPEED = 299_792_458.
# Internal minimum range of a VLP-16 (Cao et al., USENIX Security 2023).
MIN_RANGE_M = .4


@dataclass(frozen=True)
class SpooferReach:
    """What a spoofer achieves against a moving LiDAR, by the distance to the spoofed vehicle.

    ``azimuth_width_deg`` is the horizontal window in which it changes points, and ``rate`` the
    share of firings in the window that it changes. Values between the given distances are
    interpolated. The nearest value applies below the first distance. Beyond ``max_distance_m``
    the spoofer has no effect.
    """

    distances_m: tuple[float, ...]
    azimuth_width_deg: tuple[float, ...]
    rate: tuple[float, ...]
    max_distance_m: float

    def __post_init__(self) -> None:
        columns = [np.asarray(getattr(self, name), dtype=float)
                   for name in ("distances_m", "azimuth_width_deg", "rate")]
        if len({column.shape for column in columns}) != 1 or columns[0].ndim != 1 or not len(columns[0]):
            raise ValueError("SpooferReach requires one window and one rate for each distance")
        distances, widths, rates = columns
        if not all(np.isfinite(column).all() for column in columns) or (np.diff(distances) <= 0).any():
            raise ValueError("distances_m must increase, and all values must be finite")
        if (widths <= 0).any() or (widths > 360).any() or (rates <= 0).any() or (rates > 1).any():
            raise ValueError("Windows must be within (0, 360] degrees and rates within (0, 1]")
        require_positive_number(self.max_distance_m, "max_distance_m")
        for name, column in zip(("distances_m", "azimuth_width_deg", "rate"), columns):
            object.__setattr__(self, name, tuple(column.tolist()))

    def at(self, distance_m: float) -> tuple[float, float]:
        """Return the window in degrees and the rate at a distance."""
        return (float(np.interp(distance_m, self.distances_m, self.azimuth_width_deg)),
                float(np.interp(distance_m, self.distances_m, self.rate)))


_BINS_M = (5., 15., 25., 35., 45., 55.)
# Sato et al., NDSS 2025, Table XI: injection into a VLP-32c on a car at 60 km/h. The table has no
# rate, so this is the lowest outdoor rate of Table III in Sato et al., NDSS 2024.
MOVING_INJECTION = SpooferReach(_BINS_M, (4.7, 6.6, 10.4, 10.2, 8.1, 3.1), (.87,) * 6, 60.)
# Sato et al., NDSS 2025, Table VIII: removal rates at 60 km/h in the 20 degree window of that study.
MOVING_REMOVAL = SpooferReach((*_BINS_M, 65.), (20.,) * 7, (.87, .93, .97, 1., 1., 1., .97), 70.)


class LidarSpoof(ABC):
    """One change of a scan that a spoofer aims at a vehicle."""

    reach: SpooferReach
    """Where and how well the spoofer works, by distance."""

    @abstractmethod
    def check_target(self, target: SegmentTarget | None) -> None:
        """Raise ``ValueError`` if the spoof cannot use the segment target."""

    @abstractmethod
    def aim(self, target: SegmentTarget, view: SensorView) -> np.ndarray:
        """Return the world position at the center of the vehicle."""

    @abstractmethod
    def apply(self, points: np.ndarray, center: np.ndarray, target: SegmentTarget,
              view: SensorView, rng: np.random.Generator) -> np.ndarray:
        """Return the changed points. ``center`` is the aimed position in the sensor frame."""


def _checked_reach(value: SpooferReach) -> SpooferReach:
    if not isinstance(value, SpooferReach):
        raise TypeError("reach must be SpooferReach")
    return value


class VehicleInjection(LidarSpoof):
    """Add the returns of a vehicle that does not exist.

    The ``WorldPlacement`` of the segment's ``InsertionTarget`` is the position of the asset's
    origin, and ``yaw_deg`` its heading in the world. The spoofer knows the firing order of the
    LiDAR and answers each firing with the delay of the asset's surface. The sensor keeps this
    stronger pulse, so the real return of the same firing disappears.

    Every added point has an independent range error with standard deviation ``point_error_m``. All
    points of a scan share one more error with standard deviation ``scan_error_m``, which is drawn
    again for every scan. Both act along the laser beam. ``reach`` limits the window and the share
    of firings that the spoofer answers, so that a near vehicle is only partly covered.
    """

    def __init__(self, asset: MeshAsset, *, yaw_deg: float = 0., point_error_m: float = .1,
                 scan_error_m: float = .35, reach: SpooferReach = MOVING_INJECTION) -> None:
        if not isinstance(asset, MeshAsset):
            raise TypeError("asset must be a MeshAsset")
        for name, value in (("point_error_m", point_error_m), ("scan_error_m", scan_error_m)):
            require_nonnegative_number(value, name)
        if not math.isfinite(yaw_deg):
            raise ValueError("yaw_deg must be finite")
        self.asset, self.yaw_deg, self.reach = asset, float(yaw_deg), _checked_reach(reach)
        self.point_error_m, self.scan_error_m = float(point_error_m), float(scan_error_m)
        sizes = np.cumsum([0, *(len(part.vertices) for part in asset.parts)])
        self._surface = MeshRaycaster(
            np.concatenate([part.vertices for part in asset.parts]),
            np.concatenate([part.faces + size for part, size in zip(asset.parts, sizes)]))

    def check_target(self, target: SegmentTarget | None) -> None:
        if not isinstance(target, InsertionTarget) or not isinstance(target.placement, WorldPlacement):
            raise ValueError("VehicleInjection requires an InsertionTarget with a WorldPlacement")

    def _world_from_asset(self, target: SegmentTarget) -> np.ndarray:
        assert isinstance(target, InsertionTarget) and isinstance(target.placement, WorldPlacement)
        return make_pose(rotation_matrix((0., 0., self.yaw_deg)), target.placement.position_m)

    def aim(self, target: SegmentTarget, view: SensorView) -> np.ndarray:
        pose = self._world_from_asset(target)
        return pose[:3, 3] + pose[:3, 2] * self.asset.extent[2] / 2

    def apply(self, points: np.ndarray, center: np.ndarray, target: SegmentTarget,
              view: SensorView, rng: np.random.Generator) -> np.ndarray:
        width, rate = self.reach.at(float(np.linalg.norm(center[:2])))
        grid = FiringGrid.measure(points)
        channels, rays = grid.directions(float(azimuths(center[None])[0]), width)
        object_from_sensor = (np.linalg.inv(self._world_from_asset(target))
                              @ np.linalg.inv(view.sensor_from_world))
        ranges = self._surface.distances(
            np.broadcast_to(object_from_sensor[:3, 3], rays.shape), rays @ object_from_sensor[:3, :3].T)
        answered = np.isfinite(ranges) & (rng.random(len(ranges)) < rate)
        channels, rays, ranges = channels[answered], rays[answered], ranges[answered]
        ranges = ranges + rng.normal(0., self.scan_error_m) + rng.normal(0., self.point_error_m, len(ranges))
        replaced = np.isin(grid.cells(points["channel"], azimuths(coordinates(points))),
                           grid.cells(channels, azimuths(rays)))
        return np.concatenate([points[~replaced],
                               _returns(points, channels, rays * np.maximum(ranges, .1)[:, None])])


class VehicleRemoval(LidarSpoof):
    """Remove the returns of a real vehicle.

    An ``InsertionTarget`` with an ``AttachedPlacement`` names the vehicle. Its anchor and offset
    are not used. The spoofer answers the firings toward the vehicle, and the sensor keeps the
    spoofed pulse instead of the real return. This affects everything in the window around the
    vehicle, including the road. The window is ``elevation_width_deg`` high.

    ``pulse_frequency_hz`` selects the method. With a frequency, the laser fires many pulses without
    knowing the firing order (high-frequency removal, Sato et al., NDSS 2024). Each attacked return
    then moves to a random range below ``c / (2 * pulse_frequency_hz)``, and disappears if that is
    beyond ``max_range_m`` of the sensor. With ``None``, the spoofer knows the firing order and
    places every attacked return below the sensor's minimum range, where the sensor discards it
    (Cao et al., USENIX Security 2023).
    """

    def __init__(self, *, pulse_frequency_hz: float | None = 1e6, max_range_m: float = 100.,
                 elevation_width_deg: float = 16., reach: SpooferReach = MOVING_REMOVAL) -> None:
        if pulse_frequency_hz is not None:
            require_positive_number(pulse_frequency_hz, "pulse_frequency_hz")
        require_positive_number(max_range_m, "max_range_m")
        require_positive_number(elevation_width_deg, "elevation_width_deg")
        self.pulse_frequency_hz, self.max_range_m = pulse_frequency_hz, float(max_range_m)
        self.elevation_width_deg, self.reach = float(elevation_width_deg), _checked_reach(reach)

    def check_target(self, target: SegmentTarget | None) -> None:
        if not isinstance(target, InsertionTarget) or not isinstance(target.placement, AttachedPlacement):
            raise ValueError("VehicleRemoval requires an InsertionTarget with an AttachedPlacement")

    def aim(self, target: SegmentTarget, view: SensorView) -> np.ndarray:
        assert isinstance(target, InsertionTarget) and isinstance(target.placement, AttachedPlacement)
        if target.placement.host not in view.actors:
            raise ValueError(f"The scenario has no vehicle {target.placement.host!r}")
        return view.actors[target.placement.host].box_transform()[:3, 3]

    def apply(self, points: np.ndarray, center: np.ndarray, target: SegmentTarget,
              view: SensorView, rng: np.random.Generator) -> np.ndarray:
        width, rate = self.reach.at(float(np.linalg.norm(center[:2])))
        positions = coordinates(points)
        level = np.arctan2(center[2], np.linalg.norm(center[:2]))
        attacked = (within_window(azimuths(positions), float(azimuths(center[None])[0]), width)
                    & (np.abs(elevations(positions) - level) <= np.radians(self.elevation_width_deg) / 2)
                    & (rng.random(len(points)) < rate))
        if self.pulse_frequency_hz is None:
            return points[~attacked]
        ranges = rng.uniform(0., _LIGHT_SPEED / (2 * self.pulse_frequency_hz), int(attacked.sum()))
        rays = positions[attacked] / np.linalg.norm(positions[attacked], axis=1, keepdims=True)
        kept = (ranges > MIN_RANGE_M) & (ranges < self.max_range_m)
        return np.concatenate([points[~attacked], _returns(
            points, points["channel"][attacked][kept], rays[kept] * ranges[kept, None])])


def _returns(points: np.ndarray, channels: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Encode positions like the scan's own points.

    Other fields, such as the time stamp, come from the scan's point with the closest azimuth,
    because a spinning LiDAR fires all channels of one direction together.
    """
    azimuth = azimuths(positions)
    order = np.argsort(azimuths(coordinates(points)))
    known = azimuths(coordinates(points))[order]
    after = np.searchsorted(known, azimuth) % len(known)
    nearer_before = np.abs(known[after - 1] - azimuth) < np.abs(known[after] - azimuth)
    added = points[order[np.where(nearer_before, after - 1, after)]].copy()
    names = points.dtype.names or ()
    if "azimuth" in names and len(points) and points["azimuth"].min() >= 0:
        azimuth = azimuth % (2 * np.pi)
    values = {"x": positions[:, 0], "y": positions[:, 1], "z": positions[:, 2], "channel": channels,
              "azimuth": azimuth, "elevation": elevations(positions),
              "distance": np.linalg.norm(positions, axis=1)}
    for name in set(names) & set(values):
        added[name] = values[name]
    return added


__all__ = ['LidarSpoof', 'SpooferReach', 'VehicleInjection', 'VehicleRemoval']
