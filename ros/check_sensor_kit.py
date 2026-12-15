"""Verify the installed sensor kit in the derived Autoware image."""
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import yaml


_UPSTREAM_KIT = "awsim_sensor_kit"
_KIT = "avsectester_sensor_kit"
_RADAR_LINK = "radar_front_center_link"


def _package_share(package: str) -> Path:
    path = subprocess.check_output(("ros2", "pkg", "prefix", "--share", package), text=True)
    print(f"{package}: {path.strip()}")
    return Path(path.strip())


def _links(vehicle: Path, sensor_model: str, config: Path) -> set[str]:
    urdf = subprocess.check_output(
        ("xacro", str(vehicle), "vehicle_model:=sample_vehicle",
         f"sensor_model:={sensor_model}", f"config_dir:={config}"),
    )
    return {link.attrib["name"] for link in ET.fromstring(urdf).findall("link")}


def _check_calibrations(upstream: Path, config: Path) -> None:
    for name in ("sensors_calibration.yaml", "sensor_kit_calibration.yaml"):
        expected = yaml.safe_load((upstream / name).read_text())
        actual = yaml.safe_load((config / name).read_text())
        if name == "sensors_calibration.yaml":
            if actual["base_link"].pop(_RADAR_LINK, None) is None:
                raise SystemExit(f"Missing {_RADAR_LINK} calibration in {name}")
        if actual != expected:
            raise SystemExit(f"{name} differs from the Autoware 1.9.0 awsim calibration")
        print(f"{name}: awsim entries match")


def main() -> None:
    _package_share("avsectester_carla_radar_driver")
    _package_share(f"{_KIT}_launch")
    config = _package_share(f"{_KIT}_description") / "config"
    upstream = _package_share(f"{_UPSTREAM_KIT}_description") / "config"
    vehicle = _package_share("tier4_vehicle_launch") / "urdf" / "vehicle.xacro"

    _check_calibrations(upstream, config)
    awsim_links = _links(vehicle, _UPSTREAM_KIT, upstream)
    kit_links = _links(vehicle, _KIT, config)
    if _RADAR_LINK in awsim_links or kit_links != awsim_links | {_RADAR_LINK}:
        raise SystemExit("Radar-kit URDF must contain all awsim links and the forward radar link")
    print(f"URDF contains all {len(awsim_links)} awsim links and {_RADAR_LINK}")

    subprocess.run(("ros2", "launch", f"{_KIT}_launch", "sensing.launch.xml", "--show-args"),
                   check=True)


if __name__ == "__main__":
    main()
