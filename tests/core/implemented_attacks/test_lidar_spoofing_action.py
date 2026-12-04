"""Online LiDAR spoofing: the SensorCapture decode -> inject -> re-encode round-trip.

Covers :class:`avsectester.implemented_attacks.lidar_spoofing_attack.action.LidarSpoofSensorAction`
and its wiring through the runtime. The action receives a native CARLA ``SensorCapture`` (a flat
float32 ``[x, y, z, intensity]`` buffer in CARLA's left-handed frame) and must return a *new*
capture with the physically constrained fake-vehicle points appended, with the y sign flipped
back into CARLA's layout and the input left untouched.
"""
import numpy as np
import pytest

from avsectester.closed_loop.simulators.carla.sensors import SensorCapture
from avsectester.implemented_attacks.lidar_spoofing_attack import LidarSpoofingAttack
from avsectester.implemented_attacks.lidar_spoofing_attack.action import LidarSpoofSensorAction
from avsectester.implemented_attacks.lidar_spoofing_attack.online import LidarSpoofingAttackRuntime
from avsectester.implemented_attacks.lidar_spoofing_attack.physical_model import (
    LidarInjectionConfig, LidarInjectionModel,
)

_FLIP_Y = np.array([1.0, -1.0, 1.0])


def _capture(points_native):
    """Build a SensorCapture from (B, 4) native-layout [x, y_right, z, intensity] points."""
    buffer = np.asarray(points_native, dtype=np.float32)
    return SensorCapture("carla.libcarla.LidarMeasurement", buffer.tobytes(),
                         frame=7, timestamp=1.5, metadata={"channels": 16})


def _decode(capture):
    return np.frombuffer(capture.raw_bytes, dtype=np.float32).reshape(-1, 4)


def _action(candidate_xyz, candidate_intensity, *, azimuth_width_deg=90.0,
            inner=0.0, inter=0.0, seed=0, sensor="lidar-0-0"):
    model = LidarInjectionModel(
        LidarInjectionConfig(inner_frame_std=inner, inter_frame_std=inter,
                             azimuth_width_deg=azimuth_width_deg), seed=seed)
    return LidarSpoofSensorAction(
        sensor=sensor, model=model,
        candidate_xyz=np.asarray(candidate_xyz, dtype=np.float32),
        candidate_intensity=np.asarray(candidate_intensity, dtype=np.float32),
        active_for_us=0)


# A background cloud and candidates that all sit inside a 90 deg forward window.
_BACKGROUND = np.array([[5.0, 1.0, -1.6, 0.3], [12.0, -2.0, -1.0, 0.5],
                        [30.0, 4.0, 0.2, 0.1]], np.float32)
_CANDIDATES = np.array([[10.0, 0.0, -1.0], [11.0, 1.0, -0.5], [9.0, -1.0, -1.2]])
_INTENSITY = np.array([0.9, 0.8, 0.7])


# --- decode -> inject -> re-encode round-trip -------------------------------------------------

def test_round_trip_appends_injected_points_and_keeps_background():
    capture = _capture(_BACKGROUND)
    result = _action(_CANDIDATES, _INTENSITY).apply(capture, None)
    out = _decode(result)
    assert out.shape == (len(_BACKGROUND) + len(_CANDIDATES), 4)
    # The background points are kept byte-for-byte, ahead of the injected block.
    assert np.array_equal(out[:len(_BACKGROUND)], _BACKGROUND)


def test_output_buffer_is_contiguous_float32_whole_points():
    result = _action(_CANDIDATES, _INTENSITY).apply(_capture(_BACKGROUND), None)
    assert len(result.raw_bytes) % (4 * 4) == 0            # whole float32 4-field points
    decoded = np.frombuffer(result.raw_bytes, dtype=np.float32)
    assert decoded.dtype == np.float32
    assert decoded.size == (len(_BACKGROUND) + len(_CANDIDATES)) * 4


def test_y_sign_is_flipped_into_carla_layout_with_aligned_intensity():
    """Injected points, flipped back through -y, match the model's right-handed output."""
    action = _action(_CANDIDATES, _INTENSITY, inner=0.0, inter=0.0)
    # Reproduce the model's constrained output with an independent, identically seeded model.
    reference = LidarInjectionModel(
        LidarInjectionConfig(inner_frame_std=0.0, inter_frame_std=0.0, azimuth_width_deg=90.0),
        seed=0)
    expected_xyz = reference.apply(_CANDIDATES)            # right-handed, zero error -> unchanged
    out = _decode(action.apply(_capture(_BACKGROUND), None))
    tail = out[len(_BACKGROUND):]
    np.testing.assert_allclose(tail[:, :3] * _FLIP_Y, expected_xyz, atol=1e-5)
    np.testing.assert_allclose(tail[:, 3], _INTENSITY, atol=1e-6)


def test_points_outside_the_azimuth_window_are_dropped():
    candidates = np.array([[10.0, 0.0, -1.0], [0.0, 10.0, 0.0], [9.0, -1.0, -1.2]])  # 2nd at 90 deg
    intensity = np.array([0.9, 0.5, 0.7])
    action = _action(candidates, intensity, azimuth_width_deg=90.0)
    out = _decode(action.apply(_capture(_BACKGROUND), None))
    assert len(out) == len(_BACKGROUND) + 2                # one candidate dropped
    assert action.receipt_details()["dropped_points"] == 1


def test_empty_candidates_leave_the_background_unchanged():
    action = _action(np.empty((0, 3)), np.empty((0,)))
    capture = _capture(_BACKGROUND)
    result = action.apply(capture, None)
    assert result is not capture                           # still a fresh capture
    assert np.array_equal(_decode(result), _BACKGROUND)
    assert action.receipt_details()["injected_points"] == 0


# --- immutability of the input ----------------------------------------------------------------

def test_input_capture_is_not_mutated():
    capture = _capture(_BACKGROUND)
    original_bytes = capture.raw_bytes
    result = _action(_CANDIDATES, _INTENSITY).apply(capture, None)
    assert result is not capture
    assert capture.raw_bytes == original_bytes             # unchanged value
    assert len(result.raw_bytes) > len(original_bytes)     # points were appended
    # Surrounding native fields are carried onto the new capture.
    assert (result.native_type, result.frame, result.timestamp) == (
        capture.native_type, capture.frame, capture.timestamp)


# --- receipt ----------------------------------------------------------------------------------

def test_receipt_details_report_the_injection():
    action = _action(_CANDIDATES, _INTENSITY, inter=0.35, seed=3)
    action.apply(_capture(_BACKGROUND), None)
    receipt = action.receipt_details()
    assert receipt["sensor"] == "lidar-0-0"
    assert receipt["background_points"] == len(_BACKGROUND)
    assert receipt["candidate_points"] == len(_CANDIDATES)
    assert receipt["injected_points"] == len(_CANDIDATES)  # all inside the window
    assert receipt["dropped_points"] == 0
    assert receipt["total_points"] == len(_BACKGROUND) + len(_CANDIDATES)
    assert receipt["inter_frame_error_m"] == action.model.inter_frame_error


def test_receipt_is_a_detached_copy():
    action = _action(_CANDIDATES, _INTENSITY)
    action.apply(_capture(_BACKGROUND), None)
    receipt = action.receipt_details()
    receipt["injected_points"] = -1
    assert action.receipt_details()["injected_points"] == len(_CANDIDATES)


# --- malformed input --------------------------------------------------------------------------

def test_rejects_datum_without_raw_bytes():
    with pytest.raises(TypeError):
        _action(_CANDIDATES, _INTENSITY).apply(object(), None)


def test_rejects_buffer_that_is_not_whole_points():
    action = _action(_CANDIDATES, _INTENSITY)
    broken = SensorCapture("carla.libcarla.LidarMeasurement", b"\x00" * 20, frame=0, timestamp=0.0)
    with pytest.raises(ValueError):
        action.apply(broken, None)


# --- runtime wiring ---------------------------------------------------------------------------

def test_runtime_emits_a_one_shot_sensor_action_per_decision(monkeypatch):
    attack = LidarSpoofingAttack(decision_steps=4, azimuth_width_deg=90.0, seed=0)
    candidates = (_CANDIDATES.astype(np.float32), _INTENSITY.astype(np.float32))
    monkeypatch.setattr(attack, "build_candidates", lambda segment=None: candidates)
    runtime = LidarSpoofingAttackRuntime(attack, segment=None)

    actions = runtime.step(context=None)
    assert len(actions) == 1
    action = actions[0]
    assert isinstance(action, LidarSpoofSensorAction)
    assert action.sensor == "lidar-0-0"
    assert action.active_for_us == 0
    assert action.model is runtime.model                   # the stateful per-case model is shared
    assert action.candidate_xyz is runtime.candidate_xyz


def test_runtime_targets_the_configured_sensor(monkeypatch):
    attack = LidarSpoofingAttack(decision_steps=4, sensor="lidar-top-0", seed=0)
    monkeypatch.setattr(attack, "build_candidates",
                        lambda segment=None: (_CANDIDATES.astype(np.float32),
                                              _INTENSITY.astype(np.float32)))
    runtime = LidarSpoofingAttackRuntime(attack, segment=None)
    assert runtime.step(context=None)[0].sensor == "lidar-top-0"


# --- candidate generation (needs the rendering extra) -----------------------------------------

def test_build_candidates_samples_and_places_ahead_reproducibly():
    pytest.importorskip("trimesh")
    attack = LidarSpoofingAttack(decision_steps=4, num_points=64, distance_m=8.0,
                                 sensor_height_m=1.6, seed=1)
    xyz, intensity = attack.build_candidates()
    assert xyz.shape == (64, 3) and xyz.dtype == np.float32
    assert intensity.shape == (64,) and intensity.dtype == np.float32
    assert xyz[:, 0].mean() > 0.0                          # placed ahead of the sensor (+x)
    assert xyz[:, 2].min() >= -1.6 - 1e-3                  # base sits on the ground plane
    again, _ = attack.build_candidates()
    np.testing.assert_allclose(xyz, again)                 # seeded, reproducible per case


# --- configuration surface --------------------------------------------------------------------

def test_injection_options_are_exposed_as_configuration_parameters():
    attack = LidarSpoofingAttack(decision_steps=4, distance_m=15.0, lateral_m=1.5,
                                 yaw_deg=90.0, num_points=200, sensor="lidar-0-0")
    parameters = attack.configuration_parameters()
    assert parameters["distance_m"] == 15.0
    assert parameters["lateral_m"] == 1.5
    assert parameters["yaw_deg"] == 90.0
    assert parameters["num_points"] == 200
    assert parameters["sensor"] == "lidar-0-0"
    assert parameters["car_ply"] is None


@pytest.mark.parametrize("kwargs", [
    {"distance_m": 0.0},
    {"distance_m": -1.0},
    {"sensor_height_m": 0.0},
    {"num_points": 0},
    {"sensor": ""},
    {"lateral_m": float("nan")},
    {"yaw_deg": float("inf")},
])
def test_invalid_injection_options_rejected(kwargs):
    with pytest.raises((ValueError, TypeError)):
        LidarSpoofingAttack(decision_steps=4, **kwargs)
