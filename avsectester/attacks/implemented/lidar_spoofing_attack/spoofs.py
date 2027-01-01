"""What a laser spoofer changes in one LiDAR scan: an added or a removed vehicle."""
from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import TYPE_CHECKING

import numpy as np

from avsectester.attacks.insertion.placement import AttachedPlacement, InsertionTarget, WorldPlacement
from avsectester.geometry import make_pose, rotation_matrix
from avsectester.geometry.mesh import MeshRaycaster
from avsectester.rendering import MeshAsset
from avsectester.segments import SegmentTarget
from avsectester.validation import require_nonnegative_number, require_positive_number

from .scan import FiringGrid, azimuths, coordinates, within_window

if TYPE_CHECKING:
    from avsectester.closed_loop.simulators.base import SensorView


class LidarSpoof(ABC):
    """One change of a scan that a spoofer aims at a vehicle."""

    @abstractmethod
    def check_target(self, target: SegmentTarget | None) -> None:
        """Raise ``ValueError`` if the spoof cannot use the segment target."""

    @abstractmethod
    def aim(self, target: SegmentTarget, view: SensorView) -> np.ndarray:
        """Return the world position at the center of the vehicle."""

    @abstractmethod
    def apply(self, points: np.ndarray, center: np.ndarray, target: SegmentTarget,
              view: SensorView, rng: np.random.Generator, run_draw: float) -> np.ndarray:
        """Return the changed points.

        ``center`` is the aimed position in the sensor frame. ``run_draw`` is a standard normal
        value that stays the same during a run.
        """


def _checked_width(value: float) -> float:
    require_positive_number(value, "azimuth_width_deg")
    if value > 360:
        raise ValueError("azimuth_width_deg must be at most 360")
    return float(value)


class VehicleInjection(LidarSpoof):
    """Add the returns of a vehicle that does not exist (Sato et al., NDSS 2024).

    The ``WorldPlacement`` of the segment's ``InsertionTarget`` is the position of the asset's
    origin, and ``yaw_deg`` its heading in the world. Every firing that would hit the asset before
    the real scene returns the asset's surface instead. The fake vehicle therefore hides what is
    behind it and is hidden by what is in front of it, as a real one would.

    The spoofer reaches an azimuth window of ``azimuth_width_deg``. The range of each added point
    has an independent error with standard deviation ``point_error_m``. All points of a run share
    one more error with standard deviation ``run_error_m``.
    """

    def __init__(self, asset: MeshAsset, *, yaw_deg: float = 0., azimuth_width_deg: float = 80.,
                 point_error_m: float = .1, run_error_m: float = .35) -> None:
        if not isinstance(asset, MeshAsset):
            raise TypeError("asset must be a MeshAsset")
        for name, value in (("point_error_m", point_error_m), ("run_error_m", run_error_m)):
            require_nonnegative_number(value, name)
        if not math.isfinite(yaw_deg):
            raise ValueError("yaw_deg must be finite")
        self.asset, self.yaw_deg = asset, float(yaw_deg)
        self.azimuth_width_deg = _checked_width(azimuth_width_deg)
        self.point_error_m, self.run_error_m = float(point_error_m), float(run_error_m)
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
              view: SensorView, rng: np.random.Generator, run_draw: float) -> np.ndarray:
        grid = FiringGrid.measure(points)
        channels, rays = grid.directions(float(azimuths(center[None])[0]), self.azimuth_width_deg)
        object_from_sensor = (np.linalg.inv(self._world_from_asset(target))
                              @ np.linalg.inv(view.sensor_from_world))
        ranges = self._surface.distances(
            np.broadcast_to(object_from_sensor[:3, 3], rays.shape), rays @ object_from_sensor[:3, :3].T)
        hit = np.isfinite(ranges)
        ranges = ranges + run_draw * self.run_error_m + rng.normal(0., self.point_error_m, len(ranges))
        channels, rays, ranges = channels[hit], rays[hit], np.maximum(ranges[hit], .1)
        positions = coordinates(points)
        cells = grid.cells(channels, azimuths(rays))
        nearest = np.full(len(grid.channels) * grid.size, np.inf)
        scene_cells = grid.cells(points["channel"], azimuths(positions))
        np.minimum.at(nearest, scene_cells, np.linalg.norm(positions, axis=1))
        visible = ranges < nearest[cells]
        added = _returns(points, channels[visible], rays[visible] * ranges[visible, None])
        return np.concatenate([points[~np.isin(scene_cells, cells[visible])], added])


class VehicleRemoval(LidarSpoof):
    """Remove the returns of a real vehicle (Cao et al., USENIX Security 2023).

    An ``InsertionTarget`` with an ``AttachedPlacement`` names the vehicle. Its anchor and offset
    are not used. The spoofer answers each firing toward the vehicle with a pulse closer than the
    sensor's minimum range. The sensor keeps that pulse instead of the real return and then
    discards it as too close. This removes everything in an azimuth window of
    ``azimuth_width_deg`` around the vehicle, including the road. Each return is removed with
    probability ``removal_rate``.
    """

    def __init__(self, *, azimuth_width_deg: float = 45., removal_rate: float = .9) -> None:
        self.azimuth_width_deg = _checked_width(azimuth_width_deg)
        require_positive_number(removal_rate, "removal_rate")
        if removal_rate > 1:
            raise ValueError("removal_rate must be at most 1")
        self.removal_rate = float(removal_rate)

    def check_target(self, target: SegmentTarget | None) -> None:
        if not isinstance(target, InsertionTarget) or not isinstance(target.placement, AttachedPlacement):
            raise ValueError("VehicleRemoval requires an InsertionTarget with an AttachedPlacement")

    def aim(self, target: SegmentTarget, view: SensorView) -> np.ndarray:
        assert isinstance(target, InsertionTarget) and isinstance(target.placement, AttachedPlacement)
        if target.placement.host not in view.actors:
            raise ValueError(f"The scenario has no vehicle {target.placement.host!r}")
        return view.actors[target.placement.host].box_transform()[:3, 3]

    def apply(self, points: np.ndarray, center: np.ndarray, target: SegmentTarget,
              view: SensorView, rng: np.random.Generator, run_draw: float) -> np.ndarray:
        attacked = within_window(azimuths(coordinates(points)), float(azimuths(center[None])[0]),
                                 self.azimuth_width_deg)
        return points[~(attacked & (rng.random(len(points)) < self.removal_rate))]


def _returns(points: np.ndarray, channels: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Encode positions like the scan's own points, with its typical values in other fields."""
    added = np.zeros(len(positions), dtype=points.dtype)
    horizontal = np.hypot(positions[:, 0], positions[:, 1])
    azimuth = azimuths(positions)
    names = points.dtype.names or ()
    if "azimuth" in names and len(points) and points["azimuth"].min() >= 0:
        azimuth = azimuth % (2 * np.pi)
    values = {"x": positions[:, 0], "y": positions[:, 1], "z": positions[:, 2], "channel": channels,
              "azimuth": azimuth, "elevation": np.arctan2(positions[:, 2], horizontal),
              "distance": np.linalg.norm(positions, axis=1)}
    for name in names:
        added[name] = values[name] if name in values else np.median(points[name])
    return added


__all__ = ['LidarSpoof', 'VehicleInjection', 'VehicleRemoval']
