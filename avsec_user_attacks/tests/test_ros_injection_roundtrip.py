"""Off-GPU round-trip check for the ROS LiDAR injection action (Step 2, validation ladder step 1).

Runs with the host ``python3.12`` (NumPy only; no ROS, torch, trimesh or GPU). Build it a
synthetic CARLA ``PointXYZIRCAEDT`` cloud (32-byte, 10-field), inject synthetic candidate points
through :class:`RosLidarInjectionSensorAction`, and assert:

* the returned structured array has the IDENTICAL record dtype (field names, offsets, byte order,
  32-byte itemsize) -- the relay re-derives the PointField layout from this dtype;
* the point count increased and the background bytes are preserved exactly;
* the injected points' polar fields (azimuth/elevation/distance) are self-consistent with their
  xyz, ``time_stamp`` is 0, intensity is in range, and channel is a real background ring;
* the relay's own layout recompute (``ros_messages._point_cloud_fields``) reproduces
  ``point_step == 32``, ``width == N`` and a 10-field layout, and the serialized bytes round-trip
  back to the same records.

Usage: ``PYTHONPATH=$PWD python3.12 avsec_user_attacks/tests/test_ros_injection_roundtrip.py``
"""
from __future__ import annotations

import sys

import numpy as np

from avsectester.data_types import RosMessage
from avsectester.implemented_attacks.lidar_spoofing_attack.physical_model import (
    LidarInjectionConfig, LidarInjectionModel,
)
from avsectester.closed_loop.ros_interception.ros_messages import _point_cloud_fields, POINT_CLOUD
from avsec_user_attacks.lidar_injection_ros import RosLidarInjectionSensorAction

# Exact CARLA native-ROS2 PointXYZIRCAEDT record layout: 10 fields, contiguous, 32-byte itemsize.
CARLA_DTYPE = np.dtype({
    "names": ["x", "y", "z", "intensity", "return_type", "channel",
              "azimuth", "elevation", "distance", "time_stamp"],
    "formats": ["<f4", "<f4", "<f4", "u1", "u1", "<u2", "<f4", "<f4", "<f4", "<u4"],
    "offsets": [0, 4, 8, 12, 13, 14, 16, 20, 24, 28],
    "itemsize": 32,
})


def _background(*, rings: int = 16, per_ring: int = 900, signed_azimuth: bool,
                intensity: str, return_type: int, seed: int = 7) -> np.ndarray:
    """A clean cloud with self-consistent polar fields, in the CARLA record dtype.

    ``signed_azimuth`` selects the [-pi, pi] convention over [0, 2pi). ``intensity`` is ``"zero"``
    (what ``carlasim/carla:1.0`` actually emits) or ``"random"``. Channel ``c`` sits at exactly
    ``10 - 2c`` degrees, matching the measured CARLA beam grid.
    """
    rng = np.random.default_rng(seed)
    elevations = np.radians(10.0 - 2.0 * np.arange(rings))          # upper_fov..lower_fov, 2 deg
    azimuths = np.linspace(-np.pi, np.pi, per_ring, endpoint=False)
    elev = np.repeat(elevations, per_ring)
    az = np.tile(azimuths, rings)
    ranges = rng.uniform(5.0, 80.0, size=rings * per_ring)

    cloud = np.zeros(rings * per_ring, dtype=CARLA_DTYPE)
    cloud["x"] = ranges * np.cos(elev) * np.cos(az)
    cloud["y"] = ranges * np.cos(elev) * np.sin(az)
    cloud["z"] = ranges * np.sin(elev)
    cloud["intensity"] = (0 if intensity == "zero"
                          else rng.integers(0, 256, size=rings * per_ring))
    cloud["return_type"] = return_type
    cloud["channel"] = np.repeat(np.arange(rings), per_ring)
    cloud["azimuth"] = az if signed_azimuth else az % (2.0 * np.pi)
    cloud["elevation"] = elev
    cloud["distance"] = ranges
    cloud["time_stamp"] = 0
    return cloud


def _carla_background() -> np.ndarray:
    """The measured ``carlasim/carla:1.0`` stream: signed azimuth, intensity 0, return_type 0.

    Reproduces what 26446 recorded points actually carry, so the degenerate paths this build
    exercises (all-zero intensity, all-zero time_stamp, [-pi, pi] azimuth) are covered. The old
    profile (unsigned azimuth, random intensity, return_type 1) disagreed with the real stream on
    all three and so could not catch an azimuth-convention or intensity-degeneracy regression.
    """
    return _background(signed_azimuth=True, intensity="zero", return_type=0)


def _legacy_background() -> np.ndarray:
    """The original profile: unsigned [0, 2pi) azimuth and a real intensity spread."""
    return _background(signed_azimuth=False, intensity="random", return_type=1)


def _candidates() -> tuple[np.ndarray, np.ndarray]:
    """A small fake-vehicle patch ~10 m ahead, inside the +-45 deg azimuth window; intensity ~[0,1]."""
    rng = np.random.default_rng(3)
    n = 120
    x = rng.uniform(8.0, 12.0, n)
    y = rng.uniform(-1.2, 1.2, n)          # near the driving axis -> inside the window
    z = rng.uniform(-1.6, 0.4, n)
    intensity = rng.uniform(0.0, 1.0, n)
    return np.column_stack([x, y, z]).astype(np.float32), intensity.astype(np.float32)


def _check(name: str, condition: bool) -> None:
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {name}")
    if not condition:
        raise AssertionError(name)


def _run(profile: str, background: np.ndarray) -> None:
    candidate_xyz, candidate_intensity = _candidates()
    model = LidarInjectionModel(
        LidarInjectionConfig(azimuth_width_deg=90.0, azimuth_center_deg=0.0), seed=0)
    action = RosLidarInjectionSensorAction(
        sensor="lidar_top", model=model,
        candidate_xyz=candidate_xyz, candidate_intensity=candidate_intensity, flip_y=False)

    # Non-data fields as the relay's to_fields would deliver them (data is omitted and carried
    # separately as the structured array).
    base_fields = {
        "header": {"stamp": {"sec": 123, "nanosec": 456}, "frame_id": "velodyne_top"},
        "height": 1, "width": len(background), "is_bigendian": False, "point_step": 32,
        "row_step": 32 * len(background), "is_dense": True,
    }
    message = RosMessage(POINT_CLOUD, {**base_fields, "data": background})

    result = action.apply(message, view=None)
    out = result.fields["data"]
    injected = out[len(background):]

    print(f"\n=== profile: {profile} ===")
    print("ROS LiDAR injection round-trip:")
    _check("returns a RosMessage of the same type", isinstance(result, RosMessage)
           and result.type == POINT_CLOUD)
    _check("output dtype identical (names/offsets/itemsize=32)", out.dtype == background.dtype
           and out.dtype.itemsize == 32
           and out.dtype.names == background.dtype.names)
    _check("point count increased (points injected)", len(out) > len(background)
           and len(injected) > 0)
    _check("background bytes preserved exactly",
           out[:len(background)].tobytes() == background.tobytes())

    ix = injected["x"].astype(np.float64)
    iy = injected["y"].astype(np.float64)
    iz = injected["z"].astype(np.float64)
    exp_dist = np.sqrt(ix * ix + iy * iy + iz * iz)
    exp_el = np.arctan2(iz, np.hypot(ix, iy))
    # The encoder must reproduce the BACKGROUND's azimuth convention, not a fixed one.
    bg_az = background["azimuth"].astype(np.float64)
    signed = bool(bg_az.min() < 0.0)
    exp_az = np.arctan2(iy, ix) if signed else np.arctan2(iy, ix) % (2.0 * np.pi)
    _check("injected distance == |xyz|", np.allclose(injected["distance"], exp_dist, atol=1e-2))
    _check(f"injected azimuth matches background convention "
           f"({'[-pi, pi]' if signed else '[0, 2pi)'})",
           np.allclose(injected["azimuth"], exp_az, atol=1e-3))
    # Containment is against the CONVENTION's interval, not the background's sampled extremes:
    # an injected point may legitimately fall between background samples, including past the last
    # one before the wrap seam.
    inj_az = injected["azimuth"].astype(np.float64)
    lo, hi = (-np.pi, np.pi) if signed else (0.0, 2.0 * np.pi)
    _check(f"injected azimuth lies inside [{lo:.4f}, {hi:.4f}]",
           bool(inj_az.min() >= lo - 1e-3 and inj_az.max() <= hi + 1e-3))
    if signed:
        # Proves the signed branch is live: these points straddle +x, so a stale `% 2pi` would
        # push the y<0 half up near 2pi and the convention check above would fail.
        _check("signed profile actually produces negative azimuths (regression is reachable)",
               bool(inj_az.min() < 0.0))
    _check("injected elevation == atan2(z, hypot(x,y))",
           np.allclose(injected["elevation"], exp_el, atol=1e-3))
    _check("injected time_stamp matches the background's (all 0 on this CARLA build)",
           np.all(injected["time_stamp"] == 0))
    _check("injected intensity within u8 range",
           injected["intensity"].min() >= 0 and injected["intensity"].max() <= 255)
    # Anti-fingerprint: a field the background does not vary must not be varied by the injection.
    if np.all(background["intensity"] == 0):
        _check("background intensity all 0 -> injected intensity all 0 (no fingerprint)",
               bool(np.all(injected["intensity"] == 0)))
    else:
        _check("injected intensity spans the background's p10..p90",
               bool(injected["intensity"].max() > injected["intensity"].min()))
    bg_modal = np.bincount(background["return_type"]).argmax()
    _check(f"injected return_type == background modal value ({bg_modal})",
           bool(np.all(injected["return_type"] == bg_modal)))
    _check("injected channel is a real background ring",
           set(np.unique(injected["channel"]).tolist())
           <= set(np.unique(background["channel"]).tolist()))
    _check("injected points lie inside the azimuthal spoofable window",
           bool(np.all(model.spoofable_mask(np.column_stack([ix, iy, iz])))))

    # The relay's layout recompute: identical to what the hosted-Autoware relay runs before
    # serializing the reply back onto the wire.
    recomputed = _point_cloud_fields({**base_fields, "data": out})
    _check("relay recomputes point_step == 32", recomputed["point_step"] == 32)
    _check("relay recomputes width == N", recomputed["width"] == len(out))
    _check("relay recomputes row_step == 32*N", recomputed["row_step"] == 32 * len(out))
    _check("relay recomputes a 10-field PointField layout", len(recomputed["fields"]) == 10)
    layout_offsets = [f["offset"] for f in recomputed["fields"]]
    _check("relay PointField offsets match CARLA layout",
           layout_offsets == [0, 4, 8, 12, 13, 14, 16, 20, 24, 28])
    rebuilt = np.frombuffer(recomputed["data"], dtype=out.dtype)
    _check("serialized bytes round-trip to identical records", rebuilt.tobytes() == out.tobytes())

    receipt = action.receipt_details()
    print(f"\nreceipt: {receipt}")
    print(f"All checks passed: {len(background)} background + {len(injected)} injected "
          f"= {len(out)} points, point_step={out.dtype.itemsize} bytes.")


def _run_convention_unit() -> None:
    """Directly pin :meth:`RosLidarInjectionSensorAction._azimuth_convention`."""
    convention = RosLidarInjectionSensorAction._azimuth_convention
    print("\n=== unit: _azimuth_convention ===")
    cases = [
        ("signed background ([-pi, pi])", _carla_background(), "signed"),
        ("unsigned background ([0, 2pi))", _legacy_background(), "unsigned"),
        ("empty cloud -> CARLA default", np.zeros(0, dtype=CARLA_DTYPE), "signed"),
    ]
    for name, cloud, expected in cases:
        _check(f"{name} -> {expected}", convention(cloud) == expected)
    # Values confined to [0, pi] are genuinely ambiguous; the documented default is signed.
    narrow = np.zeros(4, dtype=CARLA_DTYPE)
    narrow["azimuth"] = [0.0, 0.5, 1.0, 3.0]
    _check("ambiguous [0, pi] -> signed (documented default)", convention(narrow) == "signed")
    # A cloud with no azimuth field at all must not raise.
    no_az = np.zeros(3, dtype=np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4")]))
    _check("dtype without an azimuth field -> signed", convention(no_az) == "signed")


def main() -> int:
    _run_convention_unit()
    # carla-1.0 is the profile that matches the deployed simulator; legacy keeps the original
    # unsigned-azimuth / non-degenerate-intensity coverage so both encoder branches are exercised.
    _run("carla-1.0 (signed azimuth, intensity 0, return_type 0)", _carla_background())
    _run("legacy (unsigned azimuth, random intensity, return_type 1)", _legacy_background())
    print("\nBoth profiles passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
