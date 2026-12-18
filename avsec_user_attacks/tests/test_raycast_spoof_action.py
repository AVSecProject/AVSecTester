"""Off-GPU tests for the closed-loop ray-cast spoofing action, without CARLA or a simulator.

The action's contract with the framework is narrow: it receives a native CARLA LiDAR capture
(a flat ``float32`` ``[x, y, z, intensity]`` buffer in CARLA's **left-handed** frame) on
``raw_bytes``, and must return a new capture of the same shape. Everything it does in between --
recovering the firing grid from bare geometry, the handedness flips, the shadow -- can be checked
against a synthetic capture built on that same grid.

Run (no ROS, torch, trimesh or GPU needed beyond what the mesh loader uses)::

    PYTHONPATH=$PWD python3 avsec_user_attacks/tests/test_raycast_spoof_action.py
"""
from __future__ import annotations

from dataclasses import dataclass
import sys

import numpy as np

from avsectester.implemented_attacks.lidar_spoofing_attack.physical_model import (
    LidarInjectionConfig, LidarInjectionModel,
)
from avsec_user_attacks.raycast_spoofing import (
    DelayedLidarSpoofingAttack, RaycastLidarSpoofingAttack, RaycastSpoofSensorAction,
    _to_right_handed,
)

FAILURES: list[str] = []


def _check(name: str, condition: bool) -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {name}")
    if not condition:
        FAILURES.append(name)


@dataclass(frozen=True)
class FakeCapture:
    """The only part of a ``SensorCapture`` the action touches."""

    raw_bytes: bytes
    sensor_id: str = "lidar-0-0"


def _ground_capture(beam, *, height_m: float, max_range_m: float) -> np.ndarray:
    """A synthetic flat-road capture, on the sensor's own grid, in CARLA's native layout.

    Every downward beam is fired at every azimuth bin and stopped by the road, which is exactly
    the geometry the phantom has to cut a shadow out of.
    """
    channel = np.repeat(np.arange(beam.channels), beam.azimuth_bins)
    azimuth_bin = np.tile(np.arange(beam.azimuth_bins), beam.channels)
    elevation = beam.elevations_rad()[channel]
    azimuth = beam.azimuths_rad()[azimuth_bin]
    down = elevation < -1e-9
    channel, azimuth, elevation = channel[down], azimuth[down], elevation[down]
    distance = height_m / -np.sin(elevation)
    keep = distance <= max_range_m
    distance, azimuth, elevation = distance[keep], azimuth[keep], elevation[keep]
    cos_e = np.cos(elevation)
    xyz = np.stack([distance * cos_e * np.cos(azimuth), distance * cos_e * np.sin(azimuth),
                    distance * np.sin(elevation)], axis=1)
    native = np.empty((len(xyz), 4), dtype=np.float32)
    native[:, 0] = xyz[:, 0]
    native[:, 1] = -xyz[:, 1]      # right-handed -> CARLA native
    native[:, 2] = xyz[:, 2]
    native[:, 3] = 0.5
    return native


def _build(distance_m: float = 5.0, **kwargs):
    attack = RaycastLidarSpoofingAttack(
        decision_steps=20, max_segments=1, distance_m=distance_m, lateral_m=0.0, yaw_deg=180.0,
        sensor_height_m=1.6, seed=0, channels=32, upper_fov_deg=2.4, lower_fov_deg=-17.6,
        points_per_second=1_120_000, rotation_frequency=20.0, max_range_m=70.0, **kwargs)
    beam = attack.build_beam()
    xyz, cell, intensity = attack.build_scan(beam)
    return attack, beam, xyz, cell, intensity


def test_beam_grid_matches_the_blueprint() -> None:
    print("\nbeam grid from the CarlaLidar blueprint")
    _, beam, _, _, _ = _build()
    _check("1 120 000 / 20 / 32 = 1750 azimuth bins", beam.azimuth_bins == 1750)
    _check("32 channels spanning +2.4 .. -17.6 deg",
           beam.channels == 32
           and abs(np.degrees(beam.elevations_rad()[0]) - 2.4) < 1e-9
           and abs(np.degrees(beam.elevations_rad()[-1]) + 17.6) < 1e-9)


def test_scan_is_on_the_grid() -> None:
    print("\nthe phantom scan sits on the sensor's own grid")
    _, beam, xyz, cell, intensity = _build()
    _check("the scan returns points", len(xyz) > 50)
    _check("every return has a distinct firing cell", len(np.unique(cell)) == len(cell))
    _check("no return is off a beam elevation",
           beam.off_beam_fraction(np.arcsin(xyz[:, 2] / np.linalg.norm(xyz, axis=1))) == 0.0)
    _check("intensity stays in [0, 1]", bool(intensity.min() >= 0.0 and intensity.max() <= 1.0))
    ahead = xyz[:, 0]
    _check("the body sits around 5 m ahead", bool(2.0 < ahead.min() and ahead.max() < 8.0))


def test_apply_casts_a_shadow() -> None:
    print("\napply: the phantom replaces the road behind it")
    attack, beam, xyz, cell, intensity = _build()
    model = LidarInjectionModel(LidarInjectionConfig(inner_frame_std=0.0, inter_frame_std=0.0,
                                                     azimuth_width_deg=90.0,
                                                     azimuth_center_deg=0.0), seed=0)
    native = _ground_capture(beam, height_m=1.6, max_range_m=70.0)
    capture = FakeCapture(raw_bytes=native.tobytes())
    action = RaycastSpoofSensorAction(sensor="lidar-0-0", beam=beam, model=model,
                                      phantom_xyz=xyz, phantom_cell=cell,
                                      phantom_intensity=intensity)
    out = action.apply(capture, view=None)
    receipt = action.receipt_details()

    merged = np.frombuffer(out.raw_bytes, dtype=np.float32).reshape(-1, 4)
    _check("the input capture is not mutated", capture.raw_bytes == native.tobytes())
    _check("a new capture is returned", out is not capture)
    _check("the buffer stays a whole number of 4-field points", merged.size % 4 == 0)
    _check("points were injected", receipt["injected_points"] > 0)
    _check("the phantom replaced background returns -- the shadow",
           receipt["background_replaced"] > 0)
    _check("no cell ends up with two returns", receipt["duplicate_cells"] == 0)
    _check("the count obeys n_out = n_bg - replaced + injected",
           len(merged) == receipt["background_points"] - receipt["background_replaced"]
           + receipt["injected_points"])

    # The synthetic capture is a flat road and holds nothing above it, so every point standing
    # clear of the road surface in the forward corridor can only be the phantom's body.
    merged_rh = _to_right_handed(merged[:, :3])
    merged_distance = np.linalg.norm(merged_rh, axis=1)
    original_rh = _to_right_handed(native[:, :3])
    corridor = (np.abs(merged_rh[:, 1]) < 1.2) & (merged_rh[:, 0] > 0.0)
    above_road = corridor & (merged_rh[:, 2] > -1.5)
    _check("the road capture itself holds nothing above the road",
           int((original_rh[:, 2] > -1.5).sum()) == 0)
    _check("a solid body now stands above the road straight ahead",
           int(above_road.sum()) > 20)
    body_x = merged_rh[above_road, 0]
    _check("that body sits around 5 m ahead",
           bool(2.0 < body_x.min() and body_x.max() < 8.0))

    original_forward = ((np.abs(original_rh[:, 1]) < 1.2) & (original_rh[:, 0] > 5.5)
                        & (np.linalg.norm(original_rh, axis=1) < 40.0))
    merged_behind = (corridor & (merged_rh[:, 0] > 5.5) & (merged_distance < 40.0))
    _check("the road behind the phantom lost returns",
           int(merged_behind.sum()) < int(original_forward.sum()))


def test_physical_model_keeps_cells() -> None:
    print("\nthe range errors displace along the ray only")
    attack, beam, xyz, cell, intensity = _build()
    model = LidarInjectionModel(LidarInjectionConfig(inner_frame_std=0.10, inter_frame_std=0.35,
                                                     azimuth_width_deg=90.0,
                                                     azimuth_center_deg=0.0), seed=3)
    action = RaycastSpoofSensorAction(sensor="lidar-0-0", beam=beam, model=model,
                                      phantom_xyz=xyz, phantom_cell=cell,
                                      phantom_intensity=intensity)
    moved, moved_cell, moved_intensity = action._constrained_phantom()
    _check("cell and intensity stay aligned with the survivors",
           len(moved) == len(moved_cell) == len(moved_intensity))
    before = xyz[np.isin(cell, moved_cell)]
    azimuth_before = np.arctan2(before[:, 1], before[:, 0])
    azimuth_after = np.arctan2(moved[:, 1], moved[:, 0])
    _check("azimuth is preserved to 1e-9 rad",
           float(np.abs(azimuth_before - azimuth_after).max()) < 1e-9)
    recovered = beam.cell_of(beam.nearest_channel_of(
        np.arcsin(moved[:, 2] / np.linalg.norm(moved, axis=1))), beam.azimuth_bin_of(azimuth_after))
    _check("every displaced return is still in its own firing cell",
           bool(np.array_equal(np.sort(recovered), np.sort(moved_cell))))
    _check("the range actually moved", float(np.abs(
        np.linalg.norm(before, axis=1) - np.linalg.norm(moved, axis=1)).max()) > 0.01)


def test_density_falls_with_range() -> None:
    print("\na beam scan thins out with range, unlike surface sampling")
    counts = []
    for distance in (5.0, 10.0, 20.0):
        _, _, xyz, _, _ = _build(distance_m=distance)
        counts.append(len(xyz))
    print(f"    returns at 5 / 10 / 20 m: {counts}")
    _check("returns fall monotonically with range",
           counts[0] > counts[1] > counts[2])


def test_rejects_a_foreign_datum() -> None:
    print("\nthe action refuses data it cannot decode")
    _, beam, xyz, cell, intensity = _build()
    model = LidarInjectionModel(LidarInjectionConfig(), seed=0)
    action = RaycastSpoofSensorAction(sensor="lidar-0-0", beam=beam, model=model,
                                      phantom_xyz=xyz, phantom_cell=cell,
                                      phantom_intensity=intensity)
    try:
        action.apply(object(), view=None)
    except TypeError:
        _check("a datum without raw_bytes raises TypeError", True)
    else:
        _check("a datum without raw_bytes raises TypeError", False)
    try:
        action.apply(FakeCapture(raw_bytes=np.zeros(5, dtype=np.float32).tobytes()), view=None)
    except ValueError:
        _check("a buffer that is not a whole number of points raises ValueError", True)
    else:
        _check("a buffer that is not a whole number of points raises ValueError", False)


def test_activation_gate() -> None:
    print("\nboth arms open their window on the same decision")
    common = dict(decision_steps=30, max_segments=1, start_step=5, activate_after=10,
                  distance_m=5.0, yaw_deg=180.0, sensor_height_m=1.6, seed=0)
    pattern = {}
    for label, attack in (
            ("raycast", RaycastLidarSpoofingAttack(**common)),
            ("legacy_additive", DelayedLidarSpoofingAttack(num_points=400, **common))):
        runtime = attack.create_runtime(None, None)
        pattern[label] = [bool(runtime.step(None)) for _ in range(14)]
    _check("the ray-cast arm is silent for 10 decisions then acts",
           pattern["raycast"] == [False] * 10 + [True] * 4)
    _check("both arms fire on exactly the same decisions",
           pattern["raycast"] == pattern["legacy_additive"])
    try:
        RaycastLidarSpoofingAttack(decision_steps=10, activate_after=10, max_segments=1)
    except ValueError:
        _check("a gate that swallows the whole segment is rejected", True)
    else:
        _check("a gate that swallows the whole segment is rejected", False)


def main() -> int:
    test_beam_grid_matches_the_blueprint()
    test_scan_is_on_the_grid()
    test_apply_casts_a_shadow()
    test_physical_model_keeps_cells()
    test_density_falls_with_range()
    test_activation_gate()
    test_rejects_a_foreign_datum()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED:")
        for name in FAILURES:
            print(f"  - {name}")
        return 1
    print("All ray-cast spoof-action checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
