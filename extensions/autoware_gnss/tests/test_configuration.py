"""The examples must preserve the constant-to-exponential protocol when relocated."""
from pathlib import Path

import pytest

from gnss_autoware.configuration import prepare_configuration
from gnss_autoware.fusionripper import FusionRipperAttack

EXAMPLES = Path(__file__).resolve().parents[1] / "configs"


def arguments(tmp_path):
    for name in ["assets", "data", "dds"]:
        (tmp_path / name).mkdir()
    for name in ["cyclonedds.xml", "fastdds_profile.xml"]:
        (tmp_path / "dds" / name).write_text("<profiles/>\n")
    return dict(output_root=tmp_path / "outputs", assets_directory=tmp_path / "assets",
                autoware_data_directory=tmp_path / "data", dds_directory=tmp_path / "dds")


@pytest.mark.parametrize("name,cap", [("fusionripper", 5.0), ("exponential_uncapped", None),
                                     ("fixed_offset", 1.7)])
def test_profiles_and_host_path_binding(tmp_path, name, cap):
    config = prepare_configuration(EXAMPLES / (name + ".yaml"), **arguments(tmp_path),
                                   carla_port=2800, traffic_manager_port=8800, ros_domain_id=101)
    attack = config["attacks"]["adaptive"]
    assert attack["type"] == "gnss_autoware.fusionripper:FusionRipperAttack"
    assert attack["options"]["amplitude_m"] == 1.7
    assert attack["options"]["growth_factor"] == 1.05
    assert attack["options"]["max_offset_m"] == cap
    assert FusionRipperAttack(**attack["options"]).activation_station_m == -40.0
    external = config["simulator"]["options"]["external_driving_system"]["options"]
    assert external["launch_arguments"]["eagleye_carla_rpc_port"] == 2800
    assert external["ros_domain_id"] == 101
    metric = config["evaluation"]["metrics"][1]["options"]
    expected = Path(config["runs"]["output"]) / "runs/segment-00000/seed-0/adaptive_offset"
    assert list(metric["route_audit_paths"]) == [str(expected)]
    assert config["runs"]["decision_steps"] == 4800
    trajectory = config["dataset"]["options"]["recipes"]["town10hd_autoware"]["options"]["motion"]["ego"]["options"]["trajectory"]
    assert len(trajectory) == 4801
    assert not (tmp_path / "outputs").exists()


def test_invalid_shared_ports_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="must differ"):
        prepare_configuration(EXAMPLES / "fusionripper.yaml", **arguments(tmp_path),
                              carla_port=2800, traffic_manager_port=2800)


def test_launcher_dry_run_preserves_audit_binding_without_starting(tmp_path):
    import json
    import subprocess
    import sys
    import yaml

    config = prepare_configuration(EXAMPLES / "fusionripper.yaml", **arguments(tmp_path))
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config))
    launcher = EXAMPLES.parent / "tools/run_experiment.py"
    result = subprocess.run([sys.executable, str(launcher), "--config", str(path), "--dry-run"],
                            check=True, capture_output=True, text=True)
    description = json.loads(result.stdout)
    assert description["public_cli"] == ["avsectester", "run", str(path)]
    assert description["route_audit"].endswith("fusionripper/diagnostics/route_audit.json")
    assert not (tmp_path / "outputs").exists()


def test_launcher_rejects_audit_bound_to_another_run(tmp_path):
    import subprocess
    import sys
    import yaml

    config = prepare_configuration(EXAMPLES / "fusionripper.yaml", **arguments(tmp_path))
    config["evaluation"]["metrics"][1]["options"]["route_audit_paths"] = {"/other/run": "/other/audit"}
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config))
    result = subprocess.run([sys.executable, str(EXAMPLES.parent / "tools/run_experiment.py"),
                             "--config", str(path), "--dry-run"], capture_output=True, text=True)
    assert result.returncode != 0
    assert "does not match" in result.stderr
    assert not (tmp_path / "outputs").exists()
