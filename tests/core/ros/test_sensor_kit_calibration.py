"""Check that the supplied radar recipe loads and agrees with the kit's ROS calibration."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from avsectester.experiment import load_configuration


_ROOT = Path(__file__).resolve().parents[3]
_KIT_CONFIG = _ROOT / "ros/avsectester_sensor_kit_description/config"


@pytest.fixture(scope="module")
def radar_rig():
    configuration = load_configuration(_ROOT / "configs/runs/carla_autoware_radar.yaml")
    recipe = configuration.dataset.native("town10hd_autoware")
    return {entry["name"]: entry for entry in recipe.scenario["ego"]["ros_rig"]}


def test_radar_recipe_loads(radar_rig):
    radar = radar_rig["radar_front_center"]
    assert radar["blueprint"] == "sensor.other.radar"
    assert radar["parent"] == "base_link"
    assert radar["ros"] is True
    assert radar["blueprint_attributes"]["ros_name"] == "radar_front_center_link"
    assert radar["blueprint_attributes"]["ros_topic_name"] == (
        "/sensing/radar/front_center/pointcloud_raw"
    )


def _carla_to_ros_pose(transform):
    location, rotation = transform["location"], transform["rotation"]
    # CARLA uses y-right, degrees and Unreal's pitch, yaw and roll conventions.
    xyz = [location["x"], -location["y"], location["z"]]
    rpy = np.deg2rad([rotation["roll"], -rotation["pitch"], -rotation["yaw"]])
    return [*xyz, *rpy]


def test_radar_kit_calibration_matches_carla_recipe(radar_rig):
    base = yaml.safe_load((_KIT_CONFIG / "sensors_calibration.yaml").read_text())["base_link"]
    kit = yaml.safe_load((_KIT_CONFIG / "sensor_kit_calibration.yaml").read_text())
    for rig_name, calibration in (
        ("sensor_kit", base["sensor_kit_base_link"]),
        ("lidar_top", kit["sensor_kit_base_link"]["velodyne_top_base_link"]),
        ("radar_front_center", base["radar_front_center_link"]),
    ):
        expected = [calibration[axis] for axis in ("x", "y", "z", "roll", "pitch", "yaw")]
        np.testing.assert_allclose(
            _carla_to_ros_pose(radar_rig[rig_name]["transform"]), expected, rtol=0, atol=1e-7,
        )
