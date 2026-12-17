"""Spinning-LiDAR beam grid, independent of ROS, CARLA and the framework.

A mechanical spinning LiDAR does not sample a surface continuously: it fires ``channels`` lasers
at fixed elevations and latches one return per laser per azimuth step. Every point it reports
therefore sits on the discrete ``(channel, azimuth_bin)`` grid this module builds. Nothing here
imports ROS, CARLA or ``avsectester``; it is pure geometry over NumPy arrays so the same grid
drives the online attack, the native-``SensorCapture`` attack and the offline figures.

Coordinates are the right-handed LiDAR sensor frame used throughout the framework: x forward,
y left, z up, sensor at the origin, metres.

Measured against ``carlasim/carla:1.0`` (26446 points of a recorded cloud), CARLA's
``sensor.lidar.ray_cast`` reproduces this grid exactly:

* elevation of channel ``c`` is ``upper_fov - c * (upper_fov - lower_fov) / (channels - 1)``,
  i.e. ``10 - 2c`` degrees for the deployed rig, with a per-channel standard deviation of
  **exactly 0.0**;
* azimuth lands on a ``0.2`` degree grid (1801 unique values spanning -180.0 to +180.0, residual
  against the exact grid ``3.1e-05`` degrees), which is
  ``points_per_second / rotation_frequency / channels = 288000 / 10 / 16 = 1800`` steps;
* ``(channel, azimuth_bin)`` is a **perfect unique key**: 26446 points, 26446 distinct cells,
  zero duplicates, 91.8% grid occupancy (the remainder being sky and beyond-range rays).

That uniqueness is what makes the range-image view in :mod:`avsec_user_attacks.range_image`
lossless, and what lets a phantom return replace a background return cell by cell.

Note that the deployed rig is *not* a real VLP-16: a VLP-16 spans -15..+15 degrees, while this
configuration spans -20..+10. Only the channel count and the 2.0 degree spacing coincide.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

# The deployed CARLA rig (configs/carla_autoware.yaml, sensor.lidar.ray_cast blueprint).
CARLA_CHANNELS = 16
CARLA_UPPER_FOV_DEG = 10.0
CARLA_LOWER_FOV_DEG = -20.0
CARLA_POINTS_PER_SECOND = 288000
CARLA_ROTATION_FREQUENCY = 10.0
CARLA_RANGE_M = 100.0


@dataclass(frozen=True)
class BeamGrid:
    """The fixed ``(channel, azimuth_bin)`` firing grid of one spinning LiDAR.

    ``channels`` lasers are spaced evenly from ``upper_fov_deg`` down to ``lower_fov_deg``, and
    each fires ``azimuth_bins`` times per revolution. ``max_range_m`` is the sensor's maximum
    reported range; a return beyond it is dropped rather than clamped.

    Azimuth bin ``k`` is centred at ``azimuth_start_deg + k * 360 / azimuth_bins`` degrees,
    measured as ``atan2(y, x)``. The default start of -180 matches CARLA's native ROS 2 output;
    a build configured for Autoware's own convention would use 0 instead. The grid itself is
    independent of that choice -- only the reported angle changes.
    """

    channels: int = CARLA_CHANNELS
    upper_fov_deg: float = CARLA_UPPER_FOV_DEG
    lower_fov_deg: float = CARLA_LOWER_FOV_DEG
    azimuth_bins: int = 1800
    max_range_m: float = CARLA_RANGE_M
    azimuth_start_deg: float = -180.0

    def __post_init__(self) -> None:
        if not isinstance(self.channels, int) or self.channels < 1:
            raise ValueError("channels must be a positive integer")
        if not isinstance(self.azimuth_bins, int) or self.azimuth_bins < 1:
            raise ValueError("azimuth_bins must be a positive integer")
        if not (math.isfinite(self.upper_fov_deg) and math.isfinite(self.lower_fov_deg)):
            raise ValueError("upper_fov_deg and lower_fov_deg must be finite")
        if self.upper_fov_deg < self.lower_fov_deg:
            raise ValueError("upper_fov_deg must not be below lower_fov_deg")
        if not (math.isfinite(self.max_range_m) and self.max_range_m > 0.0):
            raise ValueError("max_range_m must be positive and finite")
        if not math.isfinite(self.azimuth_start_deg):
            raise ValueError("azimuth_start_deg must be finite")

    # --- construction -------------------------------------------------------------------

    @classmethod
    def from_carla_blueprint(cls, attributes: dict | None = None, **overrides) -> "BeamGrid":
        """Build the grid from ``sensor.lidar.ray_cast`` blueprint attributes.

        ``points_per_second / rotation_frequency / channels`` gives the azimuth steps per
        revolution, which is how CARLA actually distributes its budget. Accepts the attribute
        dict straight out of the experiment YAML; unknown keys are ignored.
        """
        values = dict(attributes or {})
        values.update(overrides)
        channels = int(values.get("channels", CARLA_CHANNELS))
        pps = float(values.get("points_per_second", CARLA_POINTS_PER_SECOND))
        rotation = float(values.get("rotation_frequency", CARLA_ROTATION_FREQUENCY))
        if rotation <= 0.0 or channels < 1:
            raise ValueError("rotation_frequency must be positive and channels at least 1")
        bins = int(round(pps / rotation / channels))
        if bins < 1:
            raise ValueError("points_per_second is too small for one azimuth step per channel")
        return cls(channels=channels,
                   upper_fov_deg=float(values.get("upper_fov", CARLA_UPPER_FOV_DEG)),
                   lower_fov_deg=float(values.get("lower_fov", CARLA_LOWER_FOV_DEG)),
                   azimuth_bins=bins,
                   max_range_m=float(values.get("range", CARLA_RANGE_M)))

    # --- the grid -----------------------------------------------------------------------

    @property
    def azimuth_step_rad(self) -> float:
        """Angular distance between neighbouring azimuth bins."""
        return 2.0 * math.pi / self.azimuth_bins

    def elevations_rad(self) -> np.ndarray:
        """``(channels,)`` beam elevations, channel 0 highest, evenly spaced."""
        if self.channels == 1:
            return np.array([math.radians(self.upper_fov_deg)])
        return np.radians(np.linspace(self.upper_fov_deg, self.lower_fov_deg, self.channels))

    def azimuths_rad(self) -> np.ndarray:
        """``(azimuth_bins,)`` bin-centre azimuths, ascending from ``azimuth_start_deg``."""
        start = math.radians(self.azimuth_start_deg)
        return start + np.arange(self.azimuth_bins) * self.azimuth_step_rad

    def azimuth_bin_of(self, azimuth_rad: np.ndarray) -> np.ndarray:
        """Nearest azimuth bin index for each angle, wrapped into ``[0, azimuth_bins)``.

        Exact for angles already on the grid: the measured residual of CARLA's own azimuth
        against the 0.2 degree grid is 3.1e-05 degrees, far inside half a bin.
        """
        start = math.radians(self.azimuth_start_deg)
        offset = (np.asarray(azimuth_rad, dtype=np.float64) - start) / self.azimuth_step_rad
        return np.rint(offset).astype(np.int64) % self.azimuth_bins

    def cell_of(self, channel: np.ndarray, azimuth_bin: np.ndarray) -> np.ndarray:
        """Flatten ``(channel, azimuth_bin)`` into a single ``int64`` cell id."""
        channel = np.asarray(channel, dtype=np.int64)
        azimuth_bin = np.asarray(azimuth_bin, dtype=np.int64)
        if channel.shape != azimuth_bin.shape:
            raise ValueError("channel and azimuth_bin must have the same shape")
        if channel.size and (channel.min() < 0 or channel.max() >= self.channels):
            raise ValueError("channel out of range for this grid")
        return channel * self.azimuth_bins + (azimuth_bin % self.azimuth_bins)

    @property
    def cell_count(self) -> int:
        """Total number of firing cells in one revolution."""
        return self.channels * self.azimuth_bins

    def directions(self, channel: np.ndarray, azimuth_bin: np.ndarray) -> np.ndarray:
        """``(N, 3)`` unit ray directions for paired channel and azimuth-bin indices."""
        channel = np.asarray(channel, dtype=np.int64)
        azimuth_bin = np.asarray(azimuth_bin, dtype=np.int64)
        if channel.shape != azimuth_bin.shape:
            raise ValueError("channel and azimuth_bin must have the same shape")
        elevation = self.elevations_rad()[channel]
        azimuth = self.azimuths_rad()[azimuth_bin % self.azimuth_bins]
        cos_e = np.cos(elevation)
        return np.stack([cos_e * np.cos(azimuth), cos_e * np.sin(azimuth),
                         np.sin(elevation)], axis=-1)

    def spherical_of(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(distance, azimuth_rad, elevation_rad)`` for ``(N, 3)`` sensor-frame points."""
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError("points must be an (N, 3) array")
        distance = np.linalg.norm(pts, axis=1)
        azimuth = np.arctan2(pts[:, 1], pts[:, 0])
        elevation = np.arctan2(pts[:, 2], np.hypot(pts[:, 0], pts[:, 1]))
        return distance, azimuth, elevation

    def nearest_channel_of(self, elevation_rad: np.ndarray) -> np.ndarray:
        """Index of the beam whose elevation is closest to each given elevation."""
        beams = self.elevations_rad()
        query = np.asarray(elevation_rad, dtype=np.float64)
        return np.argmin(np.abs(query[:, None] - beams[None, :]), axis=1).astype(np.int64)

    def off_beam_fraction(self, elevation_rad: np.ndarray, tolerance_deg: float = 0.01) -> float:
        """Fraction of elevations that do not sit on a beam, within ``tolerance_deg``.

        The headline number for "are these points on real laser rings?": mesh-surface sampling
        scores near 1.0 because it samples a continuous surface, while a beam-grid scan scores
        exactly 0.0.
        """
        query = np.asarray(elevation_rad, dtype=np.float64)
        if not query.size:
            return 0.0
        beams = self.elevations_rad()
        gap = np.min(np.abs(query[:, None] - beams[None, :]), axis=1)
        return float(np.mean(gap > math.radians(tolerance_deg)))


CARLA_AUTOWARE_BEAMS = BeamGrid()
'The grid of the deployed hosted-Autoware rig: 16 channels, 10..-20 deg, 1800 bins, 100 m.'


__all__ = [
    "CARLA_CHANNELS",
    "CARLA_UPPER_FOV_DEG",
    "CARLA_LOWER_FOV_DEG",
    "CARLA_POINTS_PER_SECOND",
    "CARLA_ROTATION_FREQUENCY",
    "CARLA_RANGE_M",
    "CARLA_AUTOWARE_BEAMS",
    "BeamGrid",
]
