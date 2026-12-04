"""LiDAR-spoofing physical-constraint model: azimuth window, ray-direction error, wiring.

Covers Sato et al., "LiDAR Spoofing Meets the New-Gen" (NDSS 2024), Table III / Eq. (1): the
azimuthal coverage filter (including wrap-around at +/-180 deg), ray-direction preservation under
the range error, and the once-per-case inter-frame error versus the per-point inner-frame error.
"""
import numpy as np
import pytest

from avsectester.experiment.type_registry import attack_directory_name, available_attacks
from avsectester.implemented_attacks.lidar_spoofing_attack import LidarSpoofingAttack
from avsectester.implemented_attacks.lidar_spoofing_attack.physical_model import (
    INNER_FRAME_STD_M, INTER_FRAME_STD_M, LidarInjectionConfig, LidarInjectionModel,
)


def _points(azimuth_deg, elevation_deg, range_m):
    """Build (N, 3) sensor-frame points from spherical azimuth/elevation/range arrays."""
    azimuth = np.radians(np.asarray(azimuth_deg, dtype=float))
    elevation = np.radians(np.asarray(elevation_deg, dtype=float))
    range_m = np.asarray(range_m, dtype=float)
    azimuth, elevation, range_m = np.broadcast_arrays(azimuth, elevation, range_m)
    ground = range_m * np.cos(elevation)
    return np.stack([ground * np.cos(azimuth), ground * np.sin(azimuth),
                     range_m * np.sin(elevation)], axis=1)


def _azimuth_deg(points):
    return np.degrees(np.arctan2(points[:, 1], points[:, 0]))


def _elevation_deg(points):
    return np.degrees(np.arctan2(points[:, 2], np.hypot(points[:, 0], points[:, 1])))


def _ranges(points):
    return np.linalg.norm(points, axis=1)


# --- azimuthal coverage filtering -------------------------------------------------------------

def test_spoofable_mask_centered_window():
    """A 90 deg window centred ahead keeps |azimuth| <= 45 deg and rejects the rest."""
    model = LidarInjectionModel(LidarInjectionConfig(azimuth_width_deg=90.0, azimuth_center_deg=0.0))
    points = _points([0.0, 44.9, -44.9, 45.1, -45.1, 90.0, 179.0], 0.0, 10.0)
    assert model.spoofable_mask(points).tolist() == [True, True, True, False, False, False, False]


def test_spoofable_mask_boundary_is_inclusive():
    """Points exactly on the window edge are inside."""
    model = LidarInjectionModel(LidarInjectionConfig(azimuth_width_deg=90.0))
    points = _points([45.0, -45.0], 0.0, 7.0)
    assert model.spoofable_mask(points).tolist() == [True, True]


def test_spoofable_mask_wraps_across_positive_and_negative_pi():
    """A window centred behind the sensor spans the +/-180 deg discontinuity cleanly."""
    model = LidarInjectionModel(LidarInjectionConfig(azimuth_width_deg=90.0, azimuth_center_deg=180.0))
    # 170 and -170 deg are within 45 deg of 180 deg; 180 deg itself (atan2 -> +pi) is the centre.
    points = _points([180.0, 170.0, -170.0, 134.0, -134.0, 0.0], 0.0, 12.0)
    assert model.spoofable_mask(points).tolist() == [True, True, True, False, False, False]


def test_spoofable_mask_negative_center_matches_positive_equivalent():
    """Centre -180 deg and +180 deg describe the same window across the discontinuity."""
    points = _points([180.0, -175.0, 175.0, 90.0], 0.0, 9.0)
    negative = LidarInjectionModel(LidarInjectionConfig(azimuth_width_deg=60.0, azimuth_center_deg=-180.0))
    positive = LidarInjectionModel(LidarInjectionConfig(azimuth_width_deg=60.0, azimuth_center_deg=180.0))
    assert negative.spoofable_mask(points).tolist() == positive.spoofable_mask(points).tolist()
    assert negative.spoofable_mask(points).tolist() == [True, True, True, False]


def test_full_and_zero_width_windows():
    """Width 360 deg accepts every direction; width 0 deg accepts only the exact centre azimuth."""
    points = _points([0.0, 90.0, 180.0, -90.0], 0.0, 5.0)
    full = LidarInjectionModel(LidarInjectionConfig(azimuth_width_deg=360.0))
    assert full.spoofable_mask(points).all()
    zero = LidarInjectionModel(LidarInjectionConfig(azimuth_width_deg=0.0, azimuth_center_deg=90.0))
    assert zero.spoofable_mask(points).tolist() == [False, True, False, False]


def test_apply_drops_points_outside_window():
    """apply returns only the in-window points, in input order."""
    model = LidarInjectionModel(LidarInjectionConfig(azimuth_width_deg=90.0), seed=1)
    points = _points([0.0, 90.0, 20.0], 0.0, 10.0)   # middle point is outside the window
    assert model.apply(points).shape == (2, 3)


# --- ray-direction error (Eq. 1) --------------------------------------------------------------

def test_apply_preserves_azimuth_and_elevation():
    """The error is applied along the ray, so only range changes."""
    config = LidarInjectionConfig(inner_frame_std=0.10, inter_frame_std=0.35, azimuth_width_deg=90.0)
    model = LidarInjectionModel(config, seed=7)
    points = _points(np.linspace(-40, 40, 25), np.linspace(-14, 14, 25), np.linspace(5, 50, 25))
    moved = model.apply(points)
    assert moved.shape == points.shape
    np.testing.assert_allclose(_azimuth_deg(moved), _azimuth_deg(points), atol=1e-9)
    np.testing.assert_allclose(_elevation_deg(moved), _elevation_deg(points), atol=1e-9)
    assert np.all(np.abs(_ranges(moved) - _ranges(points)) > 0)   # range genuinely perturbed


def test_range_clamped_so_points_never_cross_the_origin():
    """A large negative error is clamped to min_range, keeping the ray direction."""
    config = LidarInjectionConfig(inner_frame_std=0.0, inter_frame_std=0.0, min_range_m=1e-3)
    model = LidarInjectionModel(config, seed=0)
    model.inter_frame_error = -1000.0     # force a displacement far past the origin
    moved = model.apply(_points([0.0], 0.0, 1.0))
    np.testing.assert_allclose(_ranges(moved), [config.min_range_m])
    assert moved[0, 0] > 0   # still in front of the sensor, direction unchanged


def test_origin_point_is_dropped():
    """A point at the sensor origin has no ray direction and cannot be injected."""
    model = LidarInjectionModel(LidarInjectionConfig(), seed=0)
    points = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    assert model.apply(points).shape == (1, 3)


def test_empty_cloud_round_trips():
    model = LidarInjectionModel(LidarInjectionConfig(), seed=0)
    empty = np.empty((0, 3))
    assert model.apply(empty).shape == (0, 3)
    assert model.spoofable_mask(empty).shape == (0,)


# --- inter-frame vs inner-frame error ---------------------------------------------------------

def test_inter_frame_error_is_one_scalar_shared_across_points_and_frames():
    """With no inner error, every point in every frame shifts in range by the same scalar."""
    config = LidarInjectionConfig(inner_frame_std=0.0, inter_frame_std=0.35, azimuth_width_deg=120.0)
    model = LidarInjectionModel(config, seed=42)
    points = _points(np.linspace(-50, 50, 40), np.linspace(-10, 10, 40), np.linspace(6, 40, 40))
    frame_one = model.apply(points)
    frame_two = model.apply(points)                       # a later frame of the same case
    np.testing.assert_allclose(frame_one, frame_two)      # identical: no per-frame randomness
    shift = _ranges(frame_one) - _ranges(points)
    np.testing.assert_allclose(shift, model.inter_frame_error)
    assert model.inter_frame_error != 0.0


def test_inner_frame_error_varies_per_point_and_per_frame():
    """With no inter error, the range shift is an independent per-point, per-frame draw."""
    config = LidarInjectionConfig(inner_frame_std=0.10, inter_frame_std=0.0, azimuth_width_deg=160.0)
    model = LidarInjectionModel(config, seed=3)
    assert model.inter_frame_error == 0.0
    points = _points(np.linspace(-70, 70, 3000), 0.0, 20.0)
    shift_one = _ranges(model.apply(points)) - _ranges(points)
    shift_two = _ranges(model.apply(points)) - _ranges(points)
    assert np.std(shift_one) > 0.05                       # genuine per-point spread
    assert not np.allclose(shift_one, shift_two)          # resampled across frames
    assert abs(np.std(shift_one) - 0.10) < 0.02           # matches the configured std
    assert abs(np.mean(shift_one)) < 0.02                 # zero-mean


def test_inter_frame_error_is_reproducible_and_seed_dependent():
    same_a = LidarInjectionModel(LidarInjectionConfig(), seed=11)
    same_b = LidarInjectionModel(LidarInjectionConfig(), seed=11)
    other = LidarInjectionModel(LidarInjectionConfig(), seed=12)
    assert same_a.inter_frame_error == same_b.inter_frame_error
    assert same_a.inter_frame_error != other.inter_frame_error


def test_apply_is_reproducible_for_equal_seed_and_config():
    points = _points(np.linspace(-30, 30, 50), np.linspace(-8, 8, 50), np.linspace(5, 45, 50))
    config = LidarInjectionConfig(inner_frame_std=0.10, inter_frame_std=0.35)
    np.testing.assert_allclose(LidarInjectionModel(config, seed=5).apply(points),
                               LidarInjectionModel(config, seed=5).apply(points))


# --- configuration validation -----------------------------------------------------------------

@pytest.mark.parametrize("kwargs", [
    {"inner_frame_std": -0.1},
    {"inter_frame_std": -0.1},
    {"azimuth_width_deg": -1.0},
    {"azimuth_width_deg": 360.1},
    {"azimuth_center_deg": float("nan")},
    {"min_range_m": 0.0},
    {"min_range_m": -1.0},
])
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError):
        LidarInjectionConfig(**kwargs)


def test_default_config_matches_measured_lidar_parameters():
    config = LidarInjectionConfig()
    assert config.inner_frame_std == INNER_FRAME_STD_M == 0.10
    assert config.inter_frame_std == INTER_FRAME_STD_M == 0.35


# --- attack wiring and discovery --------------------------------------------------------------

def test_attack_is_discoverable_by_class_name():
    assert attack_directory_name("LidarSpoofingAttack") == "lidar_spoofing_attack"
    assert "LidarSpoofingAttack" in available_attacks()


def test_attack_exposes_configuration_parameters():
    attack = LidarSpoofingAttack(decision_steps=4, azimuth_width_deg=82.7, seed=2)
    parameters = attack.configuration_parameters()
    assert parameters["decision_steps"] == 4
    assert parameters["azimuth_width_deg"] == 82.7
    assert parameters["seed"] == 2
    assert parameters["inner_frame_std"] == INNER_FRAME_STD_M


def test_attack_builds_a_reproducible_per_case_model():
    attack = LidarSpoofingAttack(decision_steps=4, inter_frame_std=0.35, seed=9)
    model = attack.build_model()
    assert isinstance(model, LidarInjectionModel)
    assert model.inter_frame_error == attack.build_model().inter_frame_error


def test_attack_rejects_invalid_physical_parameters():
    with pytest.raises(ValueError):
        LidarSpoofingAttack(decision_steps=4, inner_frame_std=-1.0)


def test_attack_rejects_bad_seed():
    with pytest.raises(ValueError):
        LidarSpoofingAttack(decision_steps=4, seed=-1)
