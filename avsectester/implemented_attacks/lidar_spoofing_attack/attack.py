"""LiDAR spoofing by chosen-pattern injection (CPI): parameters and phase wiring."""
from __future__ import annotations

import math
from pathlib import Path
import zlib

import numpy as np

from avsectester.attack.attack import Attack
from avsectester.attack.segments import validate_segment_options
from avsectester.validation import require_nonnegative_integer, require_positive_integer

from .metabuilder import build_metadata
from .online import LidarSpoofingAttackRuntime
from .physical_model import (
    INNER_FRAME_STD_M, INTER_FRAME_STD_M, LidarInjectionConfig, LidarInjectionModel,
)

# The vehicle mesh shipped with the vehicle-insertion attack, reused as the fake object.
DEFAULT_CAR_PLY = (Path(__file__).resolve().parents[1]
                   / "vehicle_insertion_attack" / "models" / "real_car.ply")


class LidarSpoofingAttack(Attack):
    """LiDAR spoofing that injects chosen points under the physical-constraint model.

    The attack carries the chosen-pattern-injection parameters measured in NDSS 2024
    (Table III / Eq. 1) and builds a per-case :class:`LidarInjectionModel` for each run, so the
    inter-frame range error is fixed once per case. Chosen-pattern point generation and the
    sensor action that writes spoofed points into the LiDAR capture are not implemented yet, so
    the online phase currently takes no action; :mod:`.physical_model` holds the modelled
    azimuthal-coverage and ray-direction-error constraints.

    ``inner_frame_std`` / ``inter_frame_std`` (m), ``azimuth_width_deg`` and
    ``azimuth_center_deg`` configure the physical model. ``seed`` seeds the model's random
    errors for reproducibility. ``decision_steps``, ``max_segments`` and ``keep_tail`` control
    segment selection exactly as in the other supplied attacks.

    ``sensor`` names the target LiDAR in the observation (``lidar-0-0`` for the supplied recipe).
    The fake vehicle's points are sampled from ``car_ply`` (the shipped mesh when None) and placed
    ``distance_m`` ahead and ``lateral_m`` to the left of the sensor, rotated ``yaw_deg`` about the
    vertical axis, with its base ``sensor_height_m`` below the sensor. ``num_points`` is the number
    of candidate surface points sampled before the physical-model azimuth filter drops those
    outside the spoofable window.
    """

    def __init__(self, *, decision_steps: int, max_segments: int | None = None,
                 keep_tail: bool = False,
                 inner_frame_std: float = INNER_FRAME_STD_M,
                 inter_frame_std: float = INTER_FRAME_STD_M,
                 azimuth_width_deg: float = 90.0, azimuth_center_deg: float = 0.0,
                 seed: int = 0, sensor: str = "lidar-0-0",
                 distance_m: float = 10.0, lateral_m: float = 0.0, yaw_deg: float = 180.0,
                 sensor_height_m: float = 1.6, num_points: int = 400,
                 car_ply: str | None = None):
        validate_segment_options(decision_steps, max_segments, keep_tail)
        require_nonnegative_integer(seed, "seed")
        require_positive_integer(num_points, "num_points")
        self.decision_steps, self.max_segments, self.keep_tail = decision_steps, max_segments, keep_tail
        self.inner_frame_std = float(inner_frame_std)
        self.inter_frame_std = float(inter_frame_std)
        self.azimuth_width_deg = float(azimuth_width_deg)
        self.azimuth_center_deg = float(azimuth_center_deg)
        self.seed = seed
        if not isinstance(sensor, str) or not sensor:
            raise ValueError("sensor must be a nonempty sensor id")
        self.sensor = sensor
        self.distance_m = float(distance_m)
        self.lateral_m = float(lateral_m)
        self.yaw_deg = float(yaw_deg)
        self.sensor_height_m = float(sensor_height_m)
        self.num_points = num_points
        self.car_ply = car_ply
        if self.distance_m <= 0 or self.sensor_height_m <= 0:
            raise ValueError("distance_m and sensor_height_m must be positive")
        if not all(math.isfinite(value) for value in (self.lateral_m, self.yaw_deg)):
            raise ValueError("lateral_m and yaw_deg must be finite")
        # Construction validates the physical parameters (std >= 0, 0 <= width <= 360, ...).
        self._config = LidarInjectionConfig(
            inner_frame_std=self.inner_frame_std, inter_frame_std=self.inter_frame_std,
            azimuth_width_deg=self.azimuth_width_deg, azimuth_center_deg=self.azimuth_center_deg)

    @property
    def config(self) -> LidarInjectionConfig:
        """The physical-constraint parameters, independent of RNG state."""
        return self._config

    def _case_seed(self, segment) -> int:
        """Derive a reproducible per-case seed from ``seed`` and the segment identity."""
        if segment is None:
            return self.seed
        scenario_key = zlib.crc32(segment.scenario_id.encode("utf-8")) & 0xFFFFFFFF
        sequence = np.random.SeedSequence([self.seed, scenario_key, segment.start.position])
        return int(sequence.generate_state(1)[0])

    def build_model(self, segment=None) -> LidarInjectionModel:
        """Build the per-case physical model with its once-per-case inter-frame error."""
        return LidarInjectionModel(self._config, seed=self._case_seed(segment))

    def build_candidates(self, segment=None) -> tuple[np.ndarray, np.ndarray]:
        """Sample and place the fake vehicle's candidate points for one case.

        Returns ``(xyz (num_points, 3) float32, intensity (num_points,) float32)`` in the
        right-handed LiDAR sensor frame (x forward, y left, z up). Sampling reuses the offline
        validation helpers so the online and offline injections share one geometry, and it is
        seeded from the same per-case seed as the physical model for reproducibility. The mesh
        import is deferred to here so attack discovery does not pull in the rendering extra.
        """
        from .offline_validation import place, sample_vehicle_points

        ply = Path(self.car_ply) if self.car_ply is not None else DEFAULT_CAR_PLY
        rng = np.random.default_rng(self._case_seed(segment))
        obj_xyz, intensity = sample_vehicle_points(ply, self.num_points, rng)
        xyz = place(obj_xyz, distance_m=self.distance_m, lateral_m=self.lateral_m,
                    yaw_deg=self.yaw_deg, sensor_height_m=self.sensor_height_m)
        return xyz.astype(np.float32), intensity.astype(np.float32)

    def build_metadata(self, scenario):
        return build_metadata(self, scenario)

    def create_runtime(self, segment, artifacts):
        return LidarSpoofingAttackRuntime(self, segment)


__all__ = [
    'LidarSpoofingAttack',
]
