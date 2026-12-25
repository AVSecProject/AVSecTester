"""Check that the supplied radar recipe agrees with the kit's ROS names and calibration."""

from pathlib import Path
from xml.etree import ElementTree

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


def test_radar_kit_names_match_carla_recipe(radar_rig):
    attributes = radar_rig["radar_front_center"]["blueprint_attributes"]
    launch = ElementTree.parse(_ROOT / "ros/avsectester_sensor_kit_launch/launch/radar.launch.xml")
    remaps = {remap.get("from"): remap.get("to") for remap in launch.iter("remap")}
    assert attributes["ros_topic_name"] == remaps["input/pointcloud"]
    urdf = ElementTree.parse(_ROOT / "ros/avsectester_sensor_kit_description/urdf/sensors.xacro")
    assert attributes["ros_name"] in {link.get("name") for link in urdf.iter("link")}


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
