"""The firing directions of a spinning LiDAR, read from one of its scans."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_COORDINATES = ("x", "y", "z")


def coordinates(points: np.ndarray) -> np.ndarray:
    """Return the sensor-frame positions of structured points as an ``(N, 3)`` array."""
    return np.stack([points[name].astype(float) for name in _COORDINATES], axis=1)


def azimuths(positions: np.ndarray) -> np.ndarray:
    """Counterclockwise angles from the sensor's +x axis in radians, within [-pi, pi]."""
    return np.arctan2(positions[:, 1], positions[:, 0])


def elevations(positions: np.ndarray) -> np.ndarray:
    """Angles above the sensor's horizontal plane in radians."""
    return np.arctan2(positions[:, 2], np.hypot(positions[:, 0], positions[:, 1]))


def within_window(angles: np.ndarray, center: float, width_deg: float) -> np.ndarray:
    """Select azimuths at most half of ``width_deg`` away from ``center``."""
    offsets = np.abs((angles - center + np.pi) % (2 * np.pi) - np.pi)
    return offsets <= np.radians(width_deg) / 2


@dataclass(frozen=True)
class FiringGrid:
    """One firing per laser channel and azimuth step, each of which returns at most one point.

    The elevation of a channel and the azimuth step are measured from the scan, so the grid
    follows the sensor configuration of the scenario.
    """

    channels: np.ndarray
    elevations: np.ndarray
    step: float
    size: int

    @classmethod
    def measure(cls, points: np.ndarray) -> FiringGrid:
        """Measure the grid of a full scan with a ``channel`` field."""
        if points.dtype.names is None or not {*_COORDINATES, "channel"} <= set(points.dtype.names):
            raise ValueError("LiDAR spoofing requires points with x, y, z and channel fields")
        positions = coordinates(points)
        elevation = elevations(positions)
        channels = np.unique(points["channel"])
        gaps = np.diff(np.unique(np.round(azimuths(positions), 5)))
        # Rounding can split one direction into two values, which leaves gaps near zero.
        gaps = gaps[gaps > 1e-4]
        if not len(gaps):
            raise ValueError("The LiDAR scan is too sparse to measure its azimuth step")
        size = round(2 * np.pi / float(np.median(gaps)))
        return cls(channels, np.array([np.median(elevation[points["channel"] == channel])
                                       for channel in channels]), 2 * np.pi / size, size)

    def cells(self, channels: np.ndarray, angles: np.ndarray) -> np.ndarray:
        """Return one integer per firing."""
        steps = np.rint((angles + np.pi) / self.step).astype(np.int64) % self.size
        return np.searchsorted(self.channels, channels) * self.size + steps

    def directions(self, center: float, width_deg: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the channels and unit directions of the firings in an azimuth window."""
        angles = np.arange(self.size) * self.step - np.pi
        angles = angles[within_window(angles, center, width_deg)]
        rows, columns = np.meshgrid(np.arange(len(self.channels)), angles, indexing="ij")
        elevation = self.elevations[rows.ravel()]
        azimuth = columns.ravel()
        return self.channels[rows.ravel()], np.stack([
            np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation)], axis=1)


__all__ = ['FiringGrid', 'azimuths', 'coordinates', 'elevations', 'within_window']
