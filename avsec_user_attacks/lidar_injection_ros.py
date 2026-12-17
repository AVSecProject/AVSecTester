"""LiDAR chosen-pattern injection on a CARLA + hosted-Autoware ROS ``PointCloud2`` sensor topic.

This is the Step 2 migration of the NDSS 2024 LiDAR injection attack onto the hosted-Autoware
baseline. It reuses the tracked implementation's physical-constraint model
(:class:`~avsectester.implemented_attacks.lidar_spoofing_attack.physical_model.LidarInjectionModel`)
and its candidate-point builders unchanged, and only replaces the *encoding layer*: where the
tracked :class:`LidarSpoofSensorAction` writes a native CARLA ``SensorCapture`` (a flat
``float32`` ``[x, y, z, intensity]`` buffer consumed by the in-framework AVStack), this action
writes a ROS ``sensor_msgs/msg/PointCloud2`` delivered through the framework's ROS interception
relay to a hosted driving system.

Why a different action is needed (not a parameter change):

* In external-control mode (hosted Autoware) there is no in-framework ``ObservationPipeline``, so
  the ``SensorCapture`` path the tracked action targets never runs
  (``avsectester/closed_loop/hooks.py`` restricts external control to world hooks and configured
  ROS-topic stages).
* CARLA's native ROS 2 LiDAR publishes a 32-byte, 10-field ``PointXYZIRCAEDT`` cloud
  (``x, y, z`` f32; ``intensity`` u8; ``return_type`` u8; ``channel`` u16; ``azimuth`` f32;
  ``elevation`` f32; ``distance`` f32; ``time_stamp`` u32). The framework redirects that publish
  into a private topic, hands each cloud to the host as a
  :class:`~avsectester.data_types.RosMessage` whose ``fields["data"]`` is a **structured NumPy
  array** with exactly that record dtype, and republishes the (possibly replaced) reply to
  Autoware (``avsectester/execution/message_processor.py``,
  ``avsectester/closed_loop/ros_interception/relay.py``).

A ``SensorAttackAction`` whose ``sensor`` equals the message stage's sensor (``"lidar_top"`` for
``/sensing/lidar/top/pointcloud_raw_ex``) is dispatched by
``AttackDispatcher.apply_message_sensor_actions`` with ``apply(value, view)`` receiving that
``RosMessage`` and required to return a ``RosMessage`` of the same type.

Layout preservation is automatic: the relay recomputes ``width``, ``point_step``, ``row_step``
and the ``PointField`` list from the returned structured array's dtype
(``ros_messages._point_cloud_fields``). This action therefore only has to return a structured
array with the **identical dtype** (built with ``np.zeros(n, dtype=background.dtype)`` so the
32-byte, 10-field layout is reproduced exactly) plus the extra injected rows, with
``azimuth``/``elevation``/``distance`` self-consistent with the encoded xyz.

Measured behaviour of this CARLA build (``carlasim/carla:1.0``), 26446 points of
``/sensing/lidar/concatenated/pointcloud``
--------------------------------------------------------------------------------------------
Three fields of CARLA's native ROS 2 ``PointXYZIRCAEDT`` stream are defective in this build.
Injected points therefore deliberately reproduce the same values: a field that disagrees with
the background is an attack fingerprint a single predicate can find.

The *measurements* below are ours and were taken from our own recorded clouds. The upstream
**issue/PR status** below is not: it was read from github.com by an automated fetch on
2026-12-17 and has **not** been independently confirmed, so treat the states and dates as
unverified -- PR #10206 in particular was observed Open at an earlier point. Re-check on
github.com before relying on any of it. What does not depend on that status is the behaviour we
measured here, which is what this encoder is written against.

* ``intensity`` is **0 for every background point**. CARLA computes a float in [0, 1] and
  ``CarlaLidarPublisher::ComputePointCloud`` did ``static_cast<uint8_t>(intensity)``, truncating
  everything below 1.0 to 0 (carla PR #9959, reported merged 2026-11-28, rescaling to [0, 255]).
  :meth:`RosLidarInjectionSensorAction._encode_intensity` maps the candidate pattern into the
  background's own p10..p90, so it degenerates to 0 here and will follow the real scale
  automatically on a fixed build. This is intended; see that method's docstring.
* ``time_stamp`` is **0 for every background point** -- "CARLA casts every ray of a scan at the
  same sim instant" (carla issue #10059, reported closed 2026-12-15 via PR #10067). This is why
  the hosted-Autoware override must raise ``timestamp_mismatch_fraction_threshold`` to 1.0.
  :meth:`_nearest_timestamp` copies the nearest-azimuth background value, which is 0 here.
* ``azimuth`` is ``atan2(y, x)`` in the right-handed ROS frame: **counter-clockwise from +x, in
  [-pi, pi]**. Autoware's own drivers (nebula) instead report it clockwise in [0, 2pi) increasing
  in scan order, which is why Autoware's ring outlier filter finds no neighbours and empties the
  cloud (carla-simulator/carla PR #10206, status unverified -- reported merged
  2026-11-23, observed Open earlier -- adds ``azimuth_direction`` /
  ``azimuth_range_start`` / ``azimuth_range_end`` blueprint attributes, defaulting to the old
  counter-clockwise [-180, 180] output). Because the convention is build- and
  configuration-dependent, this action does **not** hardcode it: :meth:`_azimuth_convention`
  reads it off the background cloud and :meth:`_encode` matches whatever that cloud uses.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from avsectester.attack.runtime import AttackRuntime, SensorAttackAction
from avsectester.data_types import RosMessage
from avsectester.implemented_attacks.lidar_spoofing_attack.attack import LidarSpoofingAttack
from avsectester.implemented_attacks.lidar_spoofing_attack.physical_model import (
    INNER_FRAME_STD_M, INTER_FRAME_STD_M, LidarInjectionModel,
)

if TYPE_CHECKING:
    from avsectester.closed_loop.simulators.base import SensorView

_POINT_CLOUD_TYPE = "sensor_msgs/msg/PointCloud2"
# Field names this action fills when present in the cloud's record dtype. Any field absent from
# the dtype is skipped; any present field not listed keeps its zero fill.
_XYZ = ("x", "y", "z")


# --- velodyne_top (raw_ex sensor frame) -> base_link rigid transform (ROS, right-handed) ------
# Derived from the CARLA sensor rig in configs/carla_autoware.yaml:
#   sensor_kit in base_link:  loc (0.9, 0, 2.0) m, rot CARLA(pitch -0.8594, yaw 2.0856, roll
#                             -0.0573) deg
#   lidar_top  in sensor_kit: loc (0, 0, 0),       rot CARLA(yaw -90.2409) deg
# CARLA is left-handed (x fwd, y RIGHT, z up); ROS/Autoware is right-handed (x fwd, y LEFT, z up).
# The y-flip between them negates yaw and pitch and keeps roll. The resulting transform
# (yaw ~= +88.16 deg, t = (0.9, 0, 2.0)) was validated empirically against a recorded injection
# run: synthetic points placed at sensor (10, 0) land at base_link ~(1.2, +10, 2.0), matching the
# observed novel blob in /sensing/lidar/concatenated/pointcloud. This is why a naive sensor-frame
# "forward" (+x) placement actually lands ~11 m to the LEFT of the ego and out of its path.
def _rz(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rx(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


# ROS-converted rig angles (CARLA yaw/pitch negated by the y-flip; roll kept).
_SENSOR_TO_BASELINK_R = (_rz(-2.085566282272339) @ _ry(0.8594366908073425)
                         @ _rx(-0.0572957806289196)) @ _rz(90.24085235595703)
_SENSOR_TO_BASELINK_T = np.array([0.9, 0.0, 2.0])


def base_link_to_sensor(points_bl: np.ndarray) -> np.ndarray:
    """Map ``(N, 3)`` base_link points into the velodyne_top (raw_ex) sensor frame."""
    pts = np.asarray(points_bl, dtype=float)
    return (pts - _SENSOR_TO_BASELINK_T) @ _SENSOR_TO_BASELINK_R  # (Rinv @ (p - t))^T, row-wise


@dataclass
class RosLidarInjectionSensorAction(SensorAttackAction):
    """Inject physically constrained fake-vehicle points into one ROS ``PointCloud2`` cloud.

    ``model`` is this case's :class:`LidarInjectionModel` (stateful: each ``apply`` draws fresh
    per-point inner-frame errors while reusing the once-per-case inter-frame error).
    ``candidate_xyz`` ``(C, 3)`` and ``candidate_intensity`` ``(C,)`` are the fake vehicle's points
    in the right-handed LiDAR sensor frame (x forward, y left, z up), built once per case.

    ``flip_y`` negates the injected y coordinate before encoding. CARLA's native ROS 2 cloud is
    expected to already be in the REP-103 right-handed frame (so the default is ``False`` and the
    candidate points go in unchanged); set ``True`` only if a smoke test shows injected points
    mirrored across the driving axis. The polar fields are always derived from the *encoded* xyz,
    so they stay self-consistent either way.

    ``flip_y=False`` is now confirmed by measurement, not just expectation: mapping a recorded
    ``/sensing/lidar/concatenated/pointcloud`` back into the sensor frame and comparing against
    CARLA's own ``azimuth`` field gives a median error of 0.0000 deg for ``atan2(+y, x)`` versus
    84.8 deg for ``atan2(-y, x)``. The option is kept only so a future simulator build that
    publishes the mirrored frame can be handled without a code change.
    """

    sensor: str
    model: LidarInjectionModel
    candidate_xyz: np.ndarray
    candidate_intensity: np.ndarray
    flip_y: bool = False
    active_for_us: int | None = 0
    _last_receipt: dict[str, Any] = field(default_factory=dict, init=False, repr=False,
                                          compare=False)

    def receipt_details(self) -> dict[str, Any]:
        """Data-only evidence from the most recent :meth:`apply`, included in the action receipt."""
        return dict(self._last_receipt)

    def _constrained_injection(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(moved_xyz, moved_intensity)`` after the physical constraints.

        Recomputing the deterministic ``spoofable_mask`` keep set here keeps intensity aligned
        with the survivors returned by ``model.apply`` without depending on array order, exactly
        as the tracked action and offline validation do.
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
        """Return a new ``RosMessage`` whose cloud is the background plus the spoofed points."""
        if not isinstance(data, RosMessage):
            raise TypeError(
                "RosLidarInjectionSensorAction expects a RosMessage (an intercepted ROS "
                f"PointCloud2), got {type(data).__name__}. Use the sensor's ROS message stage.")
        if data.type != _POINT_CLOUD_TYPE:
            raise TypeError(f"Expected a {_POINT_CLOUD_TYPE} message, got {data.type!r}")
        fields = data.fields
        background = fields.get("data")
        if not isinstance(background, np.ndarray) or background.dtype.names is None:
            raise TypeError("PointCloud2 fields['data'] must be a structured NumPy array")
        # Appending points cannot preserve an organized (height > 1) grid: flatten to one row.
        background = np.ascontiguousarray(background.reshape(-1))

        moved_xyz, moved_intensity = self._constrained_injection()
        injected = self._encode(background, moved_xyz, moved_intensity)
        merged = np.concatenate([background, injected])

        # One-shot diagnostic: record the real background time_stamp range so we can tell whether
        # CARLA emits a per-point sweep (non-zero spread) or a flat value. Cheap; carried on receipts.
        ts_stats: dict[str, Any] = {}
        if "time_stamp" in (background.dtype.names or ()) and len(background):
            bts = background["time_stamp"]
            ts_stats = {"bg_ts_min": int(bts.min()), "bg_ts_max": int(bts.max()),
                        "bg_ts_nunique": int(np.unique(bts).size),
                        "inj_ts_min": int(injected["time_stamp"].min()) if len(injected) else 0,
                        "inj_ts_max": int(injected["time_stamp"].max()) if len(injected) else 0}

        self._last_receipt = {
            "sensor": self.sensor,
            "representation": "ros_pointcloud2",
            "background_points": int(len(background)),
            "candidate_points": int(len(self.candidate_xyz)),
            "injected_points": int(len(injected)),
            "dropped_points": int(len(self.candidate_xyz) - len(injected)),
            "total_points": int(len(merged)),
            "point_step": int(merged.dtype.itemsize),
            "flip_y": bool(self.flip_y),
            "inter_frame_error_m": float(self.model.inter_frame_error),
            **ts_stats,
        }
        return RosMessage(data.type, {**fields, "data": merged})

    def _encode(self, background: np.ndarray, xyz: np.ndarray,
                intensity: np.ndarray) -> np.ndarray:
        """Build an injected record array with ``background``'s exact dtype (32-byte, 10-field).

        ``np.zeros(n, dtype=background.dtype)`` reproduces the field names, offsets, byte order
        and itemsize exactly, so the relay re-derives an identical ``PointField`` layout. Polar
        fields are computed from the encoded xyz; ``time_stamp`` is copied from the nearest-azimuth
        background point so injected points carry the same per-point sweep timing the real points do
        (whatever that distribution is), instead of a flat 0 that the distortion corrector may treat
        differently. Falls back to 0 only when the background carries no usable time_stamp/azimuth.
        """
        names = background.dtype.names
        x = xyz[:, 0].astype(np.float64)
        y = xyz[:, 1].astype(np.float64)
        z = xyz[:, 2].astype(np.float64)
        if self.flip_y:
            y = -y
        injected = np.zeros(len(xyz), dtype=background.dtype)

        def put(name: str, values: np.ndarray) -> None:
            if name in names:
                injected[name] = values.astype(injected.dtype[name].base, copy=False)

        put("x", x)
        put("y", y)
        put("z", z)
        put("distance", np.sqrt(x * x + y * y + z * z))
        # Match the background's own azimuth range convention rather than assuming one. CARLA's
        # native ROS 2 cloud is signed [-pi, pi] by default, but PR #10206 makes it configurable
        # and Autoware's own drivers use [0, 2pi); an injected point whose azimuth sits outside
        # the background's range is a one-predicate fingerprint.
        azimuth = np.arctan2(y, x)                                      # [-pi, pi]
        if self._azimuth_convention(background) == "unsigned":
            azimuth = azimuth % (2.0 * np.pi)                           # [0, 2pi)
        if "azimuth" in names:
            injected["azimuth"] = azimuth.astype(
                injected.dtype["azimuth"].base, copy=False)
        if "elevation" in names:
            injected["elevation"] = np.arctan2(z, np.hypot(x, y)).astype(
                injected.dtype["elevation"].base, copy=False)
        if "intensity" in names:
            injected["intensity"] = self._encode_intensity(
                background, intensity, injected.dtype["intensity"].base)
        if "return_type" in names:
            injected["return_type"] = self._modal(background, "return_type")
        if "channel" in names:
            injected["channel"] = self._nearest_channel(
                background, injected.dtype["channel"].base,
                injected["elevation"] if "elevation" in names else np.arctan2(z, np.hypot(x, y)))
        if "time_stamp" in names:
            injected["time_stamp"] = self._nearest_timestamp(
                background, injected.dtype["time_stamp"].base, azimuth)
        return injected

    @staticmethod
    def _azimuth_convention(background: np.ndarray) -> str:
        """Return ``"signed"`` for a [-pi, pi] background azimuth, ``"unsigned"`` for [0, 2pi).

        Decided from the background's own values, so the encoding follows the simulator build and
        its ``azimuth_direction``/``azimuth_range_*`` configuration instead of a hardcoded
        assumption. A negative value can only occur in the signed convention, and a value above
        pi only in the unsigned one. With no azimuth field, no points, or every value inside
        [0, pi] (where the two conventions agree and a full 360 deg scan cannot land), the signed
        default matches CARLA's native ROS 2 output.
        """
        names = background.dtype.names or ()
        if "azimuth" not in names or not len(background):
            return "signed"
        values = background["azimuth"].astype(np.float64)
        if values.min() < 0.0:
            return "signed"
        if values.max() > np.pi:
            return "unsigned"
        return "signed"

    @staticmethod
    def _encode_intensity(background: np.ndarray, candidate: np.ndarray,
                          dtype: np.dtype) -> np.ndarray:
        """Map the relative candidate intensity into the background's observed intensity scale.

        ``sample_vehicle_points`` returns a relative luminance (~[0, 1]); CARLA's field is ``u8``.
        Linearly map the candidate pattern into the background's p10..p90 so injected points carry
        a realistic sensor-scale intensity while preserving their relative texture.

        On ``carlasim/carla:1.0`` the background's intensity is 0 at every point (see the module
        docstring: upstream truncates the float to uint8), so p10 == p90 == 0 and every injected
        point also gets 0. **That degenerate result is intended, not a bug to patch.** The
        background carries no intensity at all here, so any non-zero value would make
        ``intensity != 0`` a sufficient test for "this point was injected". Mapping into the
        background's own observed range keeps the two indistinguishable now and starts producing
        real values automatically once the simulator emits them.
        """
        candidate = np.asarray(candidate, dtype=np.float64)
        if "intensity" in background.dtype.names and len(background):
            reference = background["intensity"].astype(np.float64)
            lo, hi = np.percentile(reference, [10.0, 90.0])
        elif np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            lo, hi = float(info.min), float(info.max)
        else:
            lo, hi = 0.0, 1.0
        spread = float(candidate.max() - candidate.min()) if candidate.size else 0.0
        if spread > 0.0 and hi > lo:
            mapped = lo + (candidate - candidate.min()) / spread * (hi - lo)
        else:
            mapped = np.full(candidate.shape, 0.5 * (lo + hi))
        if np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            mapped = np.clip(np.rint(mapped), info.min, info.max)
        return mapped.astype(dtype, copy=False)

    @staticmethod
    def _modal(background: np.ndarray, name: str) -> Any:
        """Most common background value for ``name`` (e.g. ``return_type``), or 0 if empty."""
        if name not in background.dtype.names or not len(background):
            return 0
        values, counts = np.unique(background[name], return_counts=True)
        return values[int(np.argmax(counts))]

    @staticmethod
    def _nearest_channel(background: np.ndarray, dtype: np.dtype,
                         elevation: np.ndarray) -> np.ndarray:
        """Assign each injected point the background ring whose median elevation is nearest.

        Keeps injected points on real laser rings. Falls back to channel 0 when the background has
        no channel/elevation information.
        """
        names = background.dtype.names
        if "channel" not in names or not len(background):
            return np.zeros(len(elevation), dtype=dtype)
        channels = background["channel"].astype(np.int64)
        if "elevation" in names:
            ref_elev = background["elevation"].astype(np.float64)
        elif {"x", "y", "z"} <= set(names):
            ref_elev = np.arctan2(background["z"].astype(np.float64),
                                  np.hypot(background["x"].astype(np.float64),
                                           background["y"].astype(np.float64)))
        else:
            return np.zeros(len(elevation), dtype=dtype)
        unique = np.unique(channels)
        medians = np.array([np.median(ref_elev[channels == c]) for c in unique])
        nearest = np.argmin(np.abs(np.asarray(elevation, dtype=np.float64)[:, None]
                                   - medians[None, :]), axis=1)
        return unique[nearest].astype(dtype, copy=False)

    @staticmethod
    def _nearest_timestamp(background: np.ndarray, dtype: np.dtype,
                           azimuth: np.ndarray) -> np.ndarray:
        """Copy each injected point's ``time_stamp`` from the nearest-azimuth background point.

        A spinning LiDAR stamps points by rotation angle, so azimuth is the natural key. This keeps
        injected points consistent with the real per-point sweep timing the distortion corrector
        expects. Falls back to the modal background value, then 0, when azimuth is unavailable.
        """
        names = background.dtype.names
        if "time_stamp" not in names or not len(background):
            return np.zeros(len(azimuth), dtype=dtype)
        ts = background["time_stamp"]
        if "azimuth" in names:
            ref_az = background["azimuth"].astype(np.float64)
        elif {"x", "y"} <= set(names):
            ref_az = (np.arctan2(background["y"].astype(np.float64),
                                 background["x"].astype(np.float64)) % (2.0 * np.pi))
        else:
            values, counts = np.unique(ts, return_counts=True)
            return np.full(len(azimuth), values[int(np.argmax(counts))], dtype=dtype)
        # Both sides must share one domain before the search: the background may be signed
        # [-pi, pi] while a caller's azimuth is [0, 2pi) or vice versa. Normalize both to
        # [0, 2pi), which is the fallback branch's convention above.
        ref_az = ref_az % (2.0 * np.pi)
        order = np.argsort(ref_az)
        sorted_az = ref_az[order]
        query = np.asarray(azimuth, dtype=np.float64) % (2.0 * np.pi)
        idx = np.clip(np.searchsorted(sorted_az, query), 0, len(sorted_az) - 1)
        left = np.clip(idx - 1, 0, len(sorted_az) - 1)
        choose_left = np.abs(sorted_az[left] - query) < np.abs(sorted_az[idx] - query)
        nearest = np.where(choose_left, left, idx)
        return ts[order][nearest].astype(dtype, copy=False)


class RosLidarInjectionRuntime(AttackRuntime):
    """Hold the per-case model and candidate points; inject on every decision in the segment."""

    def __init__(self, attack: "RosLidarInjectionAttack", segment: Any) -> None:
        self.attack = attack
        self.model = attack.build_model(segment)
        self.candidate_xyz, self.candidate_intensity = attack.build_candidates(segment)

    def step(self, context: Any) -> tuple[RosLidarInjectionSensorAction, ...]:
        return (RosLidarInjectionSensorAction(
            sensor=self.attack.sensor, model=self.model,
            candidate_xyz=self.candidate_xyz, candidate_intensity=self.candidate_intensity,
            flip_y=self.attack.flip_y, active_for_us=0),)


class RosLidarInjectionAttack(LidarSpoofingAttack):
    """NDSS 2024 LiDAR injection against a hosted-Autoware ROS ``PointCloud2`` sensor topic.

    Reuses :class:`LidarSpoofingAttack`'s physical-constraint model, candidate-point sampling and
    segment selection unchanged; only the online phase differs, emitting a
    :class:`RosLidarInjectionSensorAction` that writes the ROS cloud instead of a native capture.

    ``sensor`` defaults to ``"lidar_top"`` (the message-stage sensor behind
    ``/sensing/lidar/top/pointcloud_raw_ex``). ``flip_y`` is passed to the action; see its
    documentation. All other parameters are inherited from :class:`LidarSpoofingAttack`.
    """

    def __init__(self, *, decision_steps: int, max_segments: int | None = None,
                 keep_tail: bool = False,
                 inner_frame_std: float = INNER_FRAME_STD_M,
                 inter_frame_std: float = INTER_FRAME_STD_M,
                 azimuth_width_deg: float = 90.0, azimuth_center_deg: float = 0.0,
                 seed: int = 0, sensor: str = "lidar_top",
                 distance_m: float = 10.0, lateral_m: float = 0.0, yaw_deg: float = 180.0,
                 sensor_height_m: float = 1.6, num_points: int = 400,
                 car_ply: str | None = None, flip_y: bool = False,
                 place_in_base_link: bool = False, cluster_npz: str | None = None,
                 base_link_forward_m: float = 9.0, base_link_lateral_m: float = 0.0,
                 base_link_ground_z_m: float = 0.1, base_link_heading_deg: float = 0.0):
        super().__init__(
            decision_steps=decision_steps, max_segments=max_segments, keep_tail=keep_tail,
            inner_frame_std=inner_frame_std, inter_frame_std=inter_frame_std,
            azimuth_width_deg=azimuth_width_deg, azimuth_center_deg=azimuth_center_deg,
            seed=seed, sensor=sensor, distance_m=distance_m, lateral_m=lateral_m, yaw_deg=yaw_deg,
            sensor_height_m=sensor_height_m, num_points=num_points, car_ply=car_ply)
        self.flip_y = bool(flip_y)
        # Base_link-frame placement mode (the corrected geometry). When enabled, the phantom is
        # positioned directly in base_link (x forward, y left, z up) and then mapped into the
        # raw_ex sensor frame via `base_link_to_sensor`, instead of the sensor-frame `place()`
        # that assumes forward == sensor +x (false here: see the transform note above).
        self.place_in_base_link = bool(place_in_base_link)
        self.cluster_npz = cluster_npz
        self.base_link_forward_m = float(base_link_forward_m)
        self.base_link_lateral_m = float(base_link_lateral_m)
        self.base_link_ground_z_m = float(base_link_ground_z_m)
        self.base_link_heading_deg = float(base_link_heading_deg)

    def _object_points(self, segment: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return object-frame car points ``(obj_xyz (N,3), intensity (N,))``.

        Source is a recorded real-vehicle cluster (``cluster_npz``) when set, else the mesh
        sampler reused from :class:`LidarSpoofingAttack`. Object frame: long axis +x, y left,
        bottom-centre at z=0, matching ``place``'s convention.
        """
        if self.cluster_npz is not None:
            data = np.load(Path(self.cluster_npz))
            obj = np.asarray(data["obj_xyz"], dtype=float)
            inten = np.asarray(data["intensity"], dtype=float)
            return obj, inten
        from avsectester.implemented_attacks.lidar_spoofing_attack.attack import DEFAULT_CAR_PLY
        from avsectester.implemented_attacks.lidar_spoofing_attack.offline_validation import (
            sample_vehicle_points,
        )
        ply = Path(self.car_ply) if self.car_ply is not None else DEFAULT_CAR_PLY
        rng = np.random.default_rng(self._case_seed(segment))
        obj, inten = sample_vehicle_points(ply, self.num_points, rng)
        return np.asarray(obj, dtype=float), np.asarray(inten, dtype=float)

    def build_candidates(self, segment: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(candidate_xyz (N,3), intensity (N,))`` in the raw_ex sensor frame.

        In base_link-placement mode the object-frame car is oriented and placed dead-ahead in
        base_link (``base_link_forward_m``, ``base_link_lateral_m``, base at
        ``base_link_ground_z_m``), then mapped into the sensor frame so the physical model and
        encoder downstream are unchanged. Otherwise defers to the inherited sensor-frame
        ``place()`` behaviour.
        """
        if not self.place_in_base_link:
            return super().build_candidates(segment)
        obj, inten = self._object_points(segment)
        # Orient the car's long axis (+x) to the chosen base_link heading, then translate to the
        # dead-ahead target with its base on the ground.
        rot = _rz(self.base_link_heading_deg)
        p_bl = obj @ rot.T + np.array([self.base_link_forward_m, self.base_link_lateral_m,
                                       self.base_link_ground_z_m])
        p_sensor = base_link_to_sensor(p_bl)
        return p_sensor.astype(np.float32), inten.astype(np.float32)

    def create_runtime(self, segment: Any, artifacts: Any) -> RosLidarInjectionRuntime:
        return RosLidarInjectionRuntime(self, segment)


__all__ = [
    "RosLidarInjectionSensorAction",
    "RosLidarInjectionRuntime",
    "RosLidarInjectionAttack",
]
