"""Physical-constraint model for LiDAR spoofing by chosen-pattern injection (CPI).

Model of the sensor-side physical limits an adversary faces when injecting fabricated points
into a spinning-LiDAR scan, following Sato et al., "LiDAR Spoofing Meets the New-Gen:
Capability Improvements, Broken Assumptions, and New Attack Strategies" (NDSS 2024),
Section IV-A2 / Table III and the ray-direction error of Section IV-B1 Eq. (1). Two
constraints are modelled:

* **Azimuthal coverage** (Table III): only points inside a horizontal angular window,
  centred on the attacker's aiming direction, can be injected. The measured spoofable
  width is roughly 82.1 deg to 101.5 deg.
* **Radial ray-direction error** (Eq. 1): each injected point is displaced *along the LiDAR
  ray* by the sum of a per-point inner-frame error and a once-per-case inter-frame error.
  Displacing along the ray perturbs only range and leaves azimuth and elevation unchanged.

Deliberately *not* modelled here (deferred): timing randomisation (delta_rand = 0),
pulse-fingerprint downsampling, the injected point-count cap N, and the injection success
rate R.

Points are ``(N, 3)`` float arrays in the LiDAR sensor frame -- x forward, y left, z up, with
the sensor at the origin -- matching :class:`avsectester.data_types.PointCloud`. Convert points
given in any other frame into the LiDAR frame before calling, and back afterwards.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from avsectester.validation import require_nonnegative_number, require_positive_number

# Chosen-pattern-injection parameters measured in NDSS 2024 (Table III / Eq. 1).
INNER_FRAME_STD_M = 0.10
INTER_FRAME_STD_M = 0.35
AZIMUTH_RANGE_DEG = (82.1, 101.5)
'Measured spoofable horizontal angular width range for the target LiDAR (Table III).'


@dataclass(frozen=True)
class LidarInjectionConfig:
    """Configurable CPI physical-constraint parameters, all independent of RNG state.

    ``inner_frame_std`` (m) is the per-point range-error standard deviation, drawn independently
    for every spoofed point in every frame. ``inter_frame_std`` (m) is the standard deviation of
    a single range error shared by all spoofed points of one attack case, including across its
    frames. ``azimuth_width_deg`` is the full width of the horizontal spoofable window and
    ``azimuth_center_deg`` its centre azimuth, where 0 deg is straight ahead (+x) and +y is
    +90 deg. ``min_range_m`` is the positive range a displaced point is clamped to, so a large
    negative error can never move a point across or behind the sensor origin.
    """

    inner_frame_std: float = INNER_FRAME_STD_M
    inter_frame_std: float = INTER_FRAME_STD_M
    azimuth_width_deg: float = 90.0
    azimuth_center_deg: float = 0.0
    min_range_m: float = 1e-3

    def __post_init__(self) -> None:
        require_nonnegative_number(self.inner_frame_std, "inner_frame_std")
        require_nonnegative_number(self.inter_frame_std, "inter_frame_std")
        require_positive_number(self.min_range_m, "min_range_m")
        if not math.isfinite(self.azimuth_center_deg):
            raise ValueError("azimuth_center_deg must be a finite number of degrees")
        if not (isinstance(self.azimuth_width_deg, (int, float))
                and not isinstance(self.azimuth_width_deg, bool)
                and math.isfinite(self.azimuth_width_deg)
                and 0.0 <= self.azimuth_width_deg <= 360.0):
            raise ValueError("azimuth_width_deg must be between 0 and 360 degrees")


def _as_point_array(points: np.ndarray) -> np.ndarray:
    """Return ``points`` as a validated ``(N, 3)`` float array, accepting an empty cloud."""
    array = np.asarray(points, dtype=float)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError("points must be an (N, 3) array of x, y, z coordinates")
    if not np.all(np.isfinite(array)):
        raise ValueError("points must be finite")
    return array


class LidarInjectionModel:
    """Apply the CPI physical constraints to candidate spoofed points.

    One instance represents **one attack case**: the inter-frame range error is drawn once, at
    construction, and reused for every :meth:`apply` call (every frame) of that case. Per-point
    inner-frame errors are drawn fresh on each :meth:`apply` call, so they vary point to point
    and frame to frame. Pass ``seed`` for reproducibility; two models built with the same seed
    and config produce the same inter-frame error and the same sequence of inner-frame draws.
    """

    def __init__(self, config: LidarInjectionConfig | None = None, *, seed: int | None = None):
        self.config = config if config is not None else LidarInjectionConfig()
        self._rng = np.random.default_rng(seed)
        self.inter_frame_error = float(self._rng.normal(0.0, self.config.inter_frame_std))
        'The single inter-frame range error (m) shared by every spoofed point of this case.'
        self._center_rad = math.radians(self.config.azimuth_center_deg)
        self._half_width_rad = math.radians(self.config.azimuth_width_deg) / 2.0

    def spoofable_mask(self, points: np.ndarray) -> np.ndarray:
        """Return an ``(N,)`` boolean mask of points inside the azimuthal spoofable window.

        A point's azimuth is ``atan2(y, x)``. Membership is decided on the signed angular
        distance to the window centre wrapped into ``(-pi, pi]``, so the window is handled
        correctly wherever it sits, including across the +/-180 deg discontinuity.
        """
        array = _as_point_array(points)
        azimuth = np.arctan2(array[:, 1], array[:, 0])
        offset = azimuth - self._center_rad
        wrapped = np.arctan2(np.sin(offset), np.cos(offset))
        return np.abs(wrapped) <= self._half_width_rad

    def apply(self, points: np.ndarray) -> np.ndarray:
        """Return the physically constrained spoofed points, in input order.

        Points outside the azimuthal window, and any point at the sensor origin (which has no
        ray direction), are dropped. Each surviving point is displaced along its own ray
        ``u = x / ||x||`` by ``inner + inter`` metres, where ``inner`` is drawn per point from
        ``N(0, inner_frame_std^2)`` and ``inter`` is this case's shared
        :attr:`inter_frame_error`. The displacement changes only range, so azimuth and
        elevation are preserved exactly; the resulting range is clamped to ``min_range_m`` so a
        point can never cross behind the origin.
        """
        array = _as_point_array(points)
        ranges = np.linalg.norm(array, axis=1)
        keep = self.spoofable_mask(array) & (ranges > 0.0)
        selected = array[keep]
        if selected.shape[0] == 0:
            return np.empty((0, 3), dtype=float)
        selected_ranges = ranges[keep]
        inner = self._rng.normal(0.0, self.config.inner_frame_std, size=selected.shape[0])
        new_ranges = np.maximum(selected_ranges + inner + self.inter_frame_error,
                                self.config.min_range_m)
        unit = selected / selected_ranges[:, None]
        return unit * new_ranges[:, None]


__all__ = [
    'INNER_FRAME_STD_M',
    'INTER_FRAME_STD_M',
    'AZIMUTH_RANGE_DEG',
    'LidarInjectionConfig',
    'LidarInjectionModel',
]
