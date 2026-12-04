"""Sensor action that writes chosen-pattern spoofed points into a CARLA LiDAR capture.

The online phase returns a :class:`LidarSpoofSensorAction` for the LiDAR sensor on every
decision. The framework hands its ``apply`` the captured data and a :class:`SensorView`, before
the driving system's ``ObservationPipeline`` runs. For a CARLA LiDAR that captured datum is a
:class:`avsectester.closed_loop.simulators.carla.sensors.SensorCapture`: a frozen wrapper over
the native ``carla.LidarMeasurement`` bytes, which are a flat ``float32`` ``[x, y, z, intensity]``
buffer in CARLA's own left-handed frame (y to the right). The surrounding avcarla LiDAR wrapper
keeps its ``flipy`` setting, so AVStack flips y back to a right-handed frame (x forward, y left,
z up) when it exports the cloud to the detector.

``apply`` therefore:

1. decodes the native buffer to ``(B, 4)`` background points, untouched and byte-for-byte kept;
2. passes this case's candidate fake-vehicle points (already in the right-handed sensor frame)
   through :class:`.physical_model.LidarInjectionModel`, keeping intensity aligned with the
   azimuth/origin keep set exactly as the offline validation does;
3. flips the y sign of the surviving points back into CARLA's left-handed layout so that, after
   the wrapper's ``flipy``, the detector sees them where the model placed them;
4. appends them to the background buffer and returns a *new* ``SensorCapture`` (via
   :func:`dataclasses.replace`) with the re-encoded bytes. The input is never mutated.

The action is intentionally decoupled from the simulator package: it needs only ``raw_bytes`` on
the datum and ``dataclasses.replace`` to rebuild it, so it imports no CARLA or rendering code.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from avsectester.attack.runtime import SensorAttackAction

from .physical_model import LidarInjectionModel

if TYPE_CHECKING:
    from avsectester.closed_loop.simulators.base import SensorView

# One native CARLA LiDAR point is four float32 values: x, y, z, intensity.
_LIDAR_FIELDS = 4


@dataclass
class LidarSpoofSensorAction(SensorAttackAction):
    """Inject physically constrained fake-vehicle points into one native CARLA LiDAR capture.

    ``model`` is this case's :class:`LidarInjectionModel`; it is stateful, so each ``apply`` call
    draws fresh per-point inner-frame errors for that frame while reusing the once-per-case
    inter-frame error. ``candidate_xyz`` (``(C, 3)``) and ``candidate_intensity`` (``(C,)``) are
    the fake vehicle's points in the right-handed LiDAR sensor frame (x forward, y left, z up),
    built once per case. ``active_for_us`` defaults to zero, so the action applies to the single
    LiDAR frame of its issuing decision.
    """

    sensor: str
    model: LidarInjectionModel
    candidate_xyz: np.ndarray
    candidate_intensity: np.ndarray
    active_for_us: int | None = 0
    _last_receipt: dict[str, Any] = field(default_factory=dict, init=False, repr=False,
                                          compare=False)

    def receipt_details(self) -> dict[str, Any]:
        """Data-only evidence from the most recent :meth:`apply`, included in the action receipt."""
        return dict(self._last_receipt)

    def _constrained_injection(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(moved_xyz, moved_intensity)`` after the physical constraints.

        ``spoofable_mask`` is deterministic, so recomputing the azimuth/origin keep set here gives
        exactly the points ``model.apply`` keeps, and intensity stays aligned with the survivors
        without depending on array order.
        """
        candidates = np.asarray(self.candidate_xyz, dtype=float)
        intensity = np.asarray(self.candidate_intensity, dtype=float)
        if candidates.ndim != 2 or candidates.shape[1] != 3:
            raise ValueError("candidate_xyz must be an (N, 3) array")
        if intensity.shape != (candidates.shape[0],):
            raise ValueError("candidate_intensity must be one value per candidate point")
        keep = self.model.spoofable_mask(candidates) & (np.linalg.norm(candidates, axis=1) > 0.0)
        moved = self.model.apply(candidates)
        moved_intensity = intensity[keep]
        if len(moved) != len(moved_intensity):  # guards against model/mask drift
            raise RuntimeError(
                f"spoofable_mask kept {len(moved_intensity)} points but apply returned "
                f"{len(moved)}; intensity alignment would be wrong")
        return moved, moved_intensity

    def apply(self, data: Any, view: SensorView) -> Any:
        """Return a new capture whose buffer is the background cloud plus the spoofed points."""
        raw = getattr(data, "raw_bytes", None)
        if raw is None:
            raise TypeError(
                "LidarSpoofSensorAction expects a native LiDAR capture with raw_bytes "
                f"(a SensorCapture), got {type(data).__name__}")
        background = np.frombuffer(raw, dtype=np.float32)
        if background.size % _LIDAR_FIELDS != 0:
            raise ValueError(
                f"LiDAR buffer of {background.size} float32 values is not a whole number of "
                f"{_LIDAR_FIELDS}-field points")
        background = background.reshape(-1, _LIDAR_FIELDS)

        moved_xyz, moved_intensity = self._constrained_injection()
        injected = np.empty((len(moved_xyz), _LIDAR_FIELDS), dtype=np.float32)
        injected[:, 0] = moved_xyz[:, 0]
        injected[:, 1] = -moved_xyz[:, 1]   # right-handed (y left) -> CARLA native (y right)
        injected[:, 2] = moved_xyz[:, 2]
        injected[:, 3] = moved_intensity

        merged = np.vstack([background, injected]).astype(np.float32, copy=False)
        self._last_receipt = {
            "sensor": self.sensor,
            "background_points": int(len(background)),
            "candidate_points": int(len(self.candidate_xyz)),
            "injected_points": int(len(injected)),
            "dropped_points": int(len(self.candidate_xyz) - len(injected)),
            "total_points": int(len(merged)),
            "inter_frame_error_m": float(self.model.inter_frame_error),
        }
        return replace(data, raw_bytes=merged.tobytes())


__all__ = [
    'LidarSpoofSensorAction',
]
