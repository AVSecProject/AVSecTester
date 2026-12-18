"""The host command chooses services from framework configuration without starting them."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest
from typer.testing import CliRunner
import yaml

import avsectester.cli as cli


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "configs" / "runs"


@pytest.mark.parametrize(("name", "expected"), [
    pytest.param("carla_phantom", {
        "simulator": "CarlaSimulator", "experiment_service": "carla-experiment",
        "mode": "exec", "up_services": ["carla-server", "carla-experiment"],
        "needs_nre": False, "uses_carla_gpu": True,
    }, id="carla"),
    pytest.param("nurec_stop_sign_patch_alpamayo_2601", {
        "simulator": "NuRecSimulator", "experiment_service": "nurec-experiment",
        "mode": "run", "up_services": [], "needs_nre": True,
        "uses_nurec_gpu": True,
    }, id="nurec"),
    pytest.param("carla_nurec_stop_sign_patch_alpamayo_2604", {
        "simulator": "CarlaNuRecSimulator", "experiment_service": "nurec-experiment",
        "mode": "run", "up_services": ["carla-server"], "needs_nre": True,
        "uses_carla_gpu": True, "uses_nurec_gpu": True,
    }, id="carla_nurec"),
    pytest.param("nuscenes_object_insertion", {
        "simulator": "RecordedReplaySimulator", "experiment_service": "carla-experiment",
        "mode": "exec", "up_services": ["carla-experiment"], "no_deps": True,
        "needs_nre": False,
    }, id="recorded"),
    pytest.param("carla_autoware", {
        "simulator": "CarlaSimulator", "experiment_service": "carla-experiment",
        "mode": "exec", "autoware_overlays": True,
    }, id="autoware"),
])
def test_services_describes_bundled_configurations(name, expected):
    completed = CliRunner().invoke(cli.app, ["services", str(RUNS / f"{name}.yaml")])
    assert completed.exit_code == 0, completed.output
    plan = json.loads(completed.output)
    assert {key: plan[key] for key in expected} == expected


def test_services_reads_inline_traffic_configuration(tmp_path):
    source = yaml.safe_load((RUNS / "nurec_stop_sign_patch_alpamayo_2601.yaml").read_text())
    component = yaml.safe_load((ROOT / "configs/simulator/nurec_surround_2601.yaml").read_text())
    component["options"]["traffic"] = {
        "type": "avsectester.closed_loop.simulators.nurec:AlpaSimTraffic",
    }
    source["simulator"] = component
    for key in ("dataset", "avstack", "segments"):
        source[key] = str((RUNS / source[key]).resolve())
    source["attacks"] = {
        name: str((RUNS / reference).resolve()) for name, reference in source["attacks"].items()
    }
    source["runs"]["output"] = str(tmp_path / "result")
    path = tmp_path / "inline.yaml"
    path.write_text(yaml.safe_dump(source))
    completed = CliRunner().invoke(cli.app, ["services", str(path)])
    assert completed.exit_code == 0, completed.output
    plan = json.loads(completed.output)
    assert plan["needs_traffic"] is True
    assert plan["needs_nre"] is True
    assert plan["experiment_service"] == "nurec-experiment"


def test_services_reports_remote_renderer_without_local_container_name(tmp_path):
    source = yaml.safe_load((RUNS / "nurec_stop_sign_patch_alpamayo_2601.yaml").read_text())
    component = yaml.safe_load((ROOT / "configs/simulator/nurec_surround_2601.yaml").read_text())
    component["options"]["renderer"]["options"]["endpoint"] = "renderer.example:50051"
    source["simulator"] = component
    for key in ("dataset", "avstack", "segments"):
        source[key] = str((RUNS / source[key]).resolve())
    source["attacks"] = {
        name: str((RUNS / reference).resolve()) for name, reference in source["attacks"].items()
    }
    source["runs"]["output"] = str(tmp_path / "result")
    path = tmp_path / "remote-renderer.yaml"
    path.write_text(yaml.safe_dump(source))
    completed = CliRunner().invoke(cli.app, ["services", str(path)])
    assert completed.exit_code == 0, completed.output
    plan = json.loads(completed.output)
    assert plan["needs_nre"] is True
    assert plan["nre_container_name"] is None


def test_services_reads_selection_configuration():
    path = ROOT / "configs/selection/carla_phantom.yaml"
    completed = CliRunner().invoke(cli.app, ["services", str(path), "--selection"])
    assert completed.exit_code == 0, completed.output
    plan = json.loads(completed.output)
    assert plan["simulator"] == "CarlaSimulator"
    assert plan["up_services"] == ["carla-server", "carla-experiment"]


def test_services_does_not_import_simulator_sdks_or_model_driver():
    program = """
import sys
from typer.testing import CliRunner
import avsectester.cli as cli

result = CliRunner().invoke(cli.app, ['services', sys.argv[1]])
assert result.exit_code == 0, result.output
assert not {'carla', 'grpc', 'alpasim_driver'} & sys.modules.keys()
"""
    path = RUNS / "carla_nurec_stop_sign_patch_alpamayo_2604.yaml"
    completed = subprocess.run(
        [sys.executable, "-B", "-c", program, str(path)],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert completed.returncode == 0, completed.stderr


def _fake_docker(tmp_path):
    executable = tmp_path / "docker"
    executable.write_text("""#!/usr/bin/env python3
import json
import os
import sys

with open(os.environ['FAKE_DOCKER_LOG'], 'a') as log:
    log.write(json.dumps(sys.argv[1:]) + '\\n')

if 'config' in sys.argv:
    print(json.dumps({'services': {
        'nurec-experiment': {'image': 'avsectester-test:nurec'},
        'carla-experiment': {'image': 'avsectester-test:carla'},
    }}))
    sys.exit(0)

if 'services' in sys.argv:
    config = sys.argv[sys.argv.index('services') + 1]
    carla = 'carla_phantom' in config or 'carla_autoware' in config
    print(json.dumps({
        'simulator': 'CarlaSimulator' if carla else 'NuRecSimulator',
        'experiment_service': 'carla-experiment' if carla else 'nurec-experiment',
        'mode': 'exec' if carla else 'run',
        'up_services': ['carla-server', 'carla-experiment'] if carla else [],
        'no_deps': False,
        'autoware_overlays': 'carla_autoware' in config,
        'needs_nre': not carla,
        'needs_traffic': os.environ.get('FAKE_TRAFFIC') == '1',
        'nre_container_name': 'avsectester-nre-50051' if not carla else None,
        'traffic_container_name': ('avsectester-trafficsim-6200'
                                   if os.environ.get('FAKE_TRAFFIC') == '1' else None),
        'uses_carla_gpu': carla,
        'uses_nurec_gpu': not carla,
    }))
    sys.exit(0)

if sys.argv[1:3] == ['image', 'inspect']:
    missing = os.environ.get('FAKE_MISSING_IMAGES', '').split(',')
    sys.exit(1 if sys.argv[3] in missing else 0)

if sys.argv[1] == 'ps' and '-aq' in sys.argv:
    if any(value.startswith('name=') for value in sys.argv):
        if os.environ.get('FAKE_FOREIGN_SERVICE') == '1':
            print('foreign-service')
        if os.environ.get('FAKE_INSPECT_FAILURE') == '1':
            print('local-service')
    elif os.environ.get('FAKE_FOREIGN_PROJECT') == '1':
        print('foreign-container')
    sys.exit(0)

if sys.argv[1] == 'inspect':
    if sys.argv[-1] == 'foreign-container':
        print('/another/checkout')
        sys.exit(0)
    if os.environ.get('FAKE_INSPECT_FAILURE') == '1':
        print('cannot inspect container', file=sys.stderr)
        sys.exit(1)
    if os.environ.get('FAKE_FOREIGN_SERVICE') == '1':
        print('a' * 64, 'a' * 32, os.getuid() + 1)
        sys.exit(0)
    sys.exit(1)

if 'down' in sys.argv:
    sys.exit(0)

raise SystemExit(f'unexpected Docker action: {sys.argv[1:]}')
""")
    executable.chmod(0o755)
    log = tmp_path / "docker.log"
    log.write_text("")
    return {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "FAKE_DOCKER_LOG": str(log)}


def _wrapper(tmp_path, project_name=None):
    wrapper = tmp_path / "checkout/bin/avsec"
    wrapper.parent.mkdir(parents=True)
    wrapper.write_bytes((ROOT / "bin/avsec").read_bytes())
    wrapper.chmod(0o755)
    if project_name is not None:
        (wrapper.parent.parent / ".env").write_text(f"COMPOSE_PROJECT_NAME={project_name}\n")
    return wrapper


def _docker_calls(tmp_path):
    return [json.loads(line) for line in (tmp_path / "docker.log").read_text().splitlines()]


def test_avsec_help(tmp_path):
    environment = _fake_docker(tmp_path)
    wrapper = _wrapper(tmp_path)
    help_result = subprocess.run(
        [str(wrapper), "--help"], capture_output=True, text=True, env=environment, check=False,
    )
    assert help_result.returncode == 0, help_result.stderr
    assert "avsec run" in help_result.stderr + help_result.stdout


@pytest.mark.parametrize(("name", "service", "mode"), [
    ("carla_phantom", "carla-experiment", "exec"),
    ("nurec_stop_sign_patch_alpamayo_2601", "nurec-experiment", "run --rm"),
])
def test_avsec_dry_run(tmp_path, name, service, mode):
    environment = _fake_docker(tmp_path)
    wrapper = _wrapper(tmp_path, "codex-test")
    completed = subprocess.run(
        [str(wrapper), "run", str(RUNS / f"{name}.yaml"), "--dry-run", "--gpu", "0"],
        capture_output=True, text=True, env=environment, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert service in completed.stdout
    assert mode in completed.stdout


def test_avsec_stops_before_compose_builds_a_missing_image(tmp_path):
    environment = {**_fake_docker(tmp_path), "FAKE_MISSING_IMAGES": "avsectester-test:nurec"}
    wrapper = _wrapper(tmp_path, "codex-test")
    completed = subprocess.run(
        [str(wrapper), "run", str(RUNS / "nurec_stop_sign_patch_alpamayo_2601.yaml"), "--dry-run"],
        capture_output=True, text=True, env=environment, check=False,
    )
    assert completed.returncode != 0
    assert "image avsectester-test:nurec for nurec-experiment is missing" in completed.stderr
    assert "run --rm nurec-experiment" not in completed.stdout
    assert any("carla-experiment" in call for call in _docker_calls(tmp_path))


def test_avsec_forwards_option_values_given_before_the_config(tmp_path):
    environment = _fake_docker(tmp_path)
    wrapper = _wrapper(tmp_path, "codex-test")
    config = RUNS / "nurec_stop_sign_patch_alpamayo_2601.yaml"
    completed = subprocess.run(
        [str(wrapper), "run", "--nre-port", "51511", "--dry-run", str(config)],
        capture_output=True, text=True, env=environment, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--nre-port 51511" in completed.stdout
    missing = subprocess.run(
        [str(wrapper), "run", str(config), "--nre-port"],
        capture_output=True, text=True, env=environment, check=False,
    )
    assert missing.returncode != 0 and "--nre-port needs a value" in missing.stderr


def test_avsec_down_requires_project_name(tmp_path):
    environment = _fake_docker(tmp_path)
    wrapper = _wrapper(tmp_path)
    completed = subprocess.run(
        [str(wrapper), "down"],
        capture_output=True, text=True, env=environment, check=False,
    )
    assert completed.returncode != 0
    assert "COMPOSE_PROJECT_NAME" in completed.stderr
    assert "--force" in completed.stderr


def test_avsec_evaluate_uses_python_cli_without_services(tmp_path):
    environment = _fake_docker(tmp_path)
    wrapper = _wrapper(tmp_path, "codex-test")
    completed = subprocess.run(
        [str(wrapper), "evaluate", str(RUNS / "carla_autoware.yaml"), "--dry-run"],
        capture_output=True, text=True, env=environment, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--entrypoint python carla-experiment -m avsectester.cli evaluate" in completed.stdout
    assert " up -d " not in completed.stdout
    assert "docker-compose.ros2.yml" not in completed.stdout


def test_avsec_up_requires_traffic_models_before_start(tmp_path):
    environment = {**_fake_docker(tmp_path), "FAKE_TRAFFIC": "1"}
    wrapper = _wrapper(tmp_path, "codex-test")
    completed = subprocess.run(
        [str(wrapper), "up", str(RUNS / "nurec_stop_sign_patch_alpamayo_2601.yaml"), "--dry-run"],
        capture_output=True, text=True, env=environment, check=False,
    )
    assert completed.returncode != 0
    assert "--models" in completed.stderr
    assert "nre serve" not in completed.stdout
    assert " up -d " not in completed.stdout
    assert not any("up" in call or "serve" in call for call in _docker_calls(tmp_path))


def test_avsec_up_uses_checkout_scoped_nre_and_traffic_names(tmp_path):
    environment = {**_fake_docker(tmp_path), "FAKE_TRAFFIC": "1"}
    wrapper = _wrapper(tmp_path, "codex-test")
    (tmp_path / "checkout/models/alpasim-trafficsim").mkdir(parents=True)
    completed = subprocess.run(
        [str(wrapper), "up", str(RUNS / "nurec_stop_sign_patch_alpamayo_2601.yaml"),
         "--models", "models/alpasim-trafficsim", "--dry-run"],
        capture_output=True, text=True, env=environment, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "nre serve" in completed.stdout
    assert "trafficsim serve" in completed.stdout
    assert re.search(r"--name avsec-[0-9a-f]{12}-avsectester-nre-50051", completed.stdout)
    assert re.search(r"--name avsec-[0-9a-f]{12}-avsectester-trafficsim-6200", completed.stdout)


def test_avsec_up_rejects_missing_traffic_models_before_start(tmp_path):
    environment = {**_fake_docker(tmp_path), "FAKE_TRAFFIC": "1"}
    wrapper = _wrapper(tmp_path, "codex-test")
    completed = subprocess.run(
        [str(wrapper), "up", str(RUNS / "nurec_stop_sign_patch_alpamayo_2601.yaml"),
         "--models", "missing-models", "--dry-run"],
        capture_output=True, text=True, env=environment, check=False,
    )
    assert completed.returncode != 0
    assert "traffic model directory" in completed.stderr
    assert "nre serve" not in completed.stdout
    assert " up -d " not in completed.stdout


def test_avsec_refuses_foreign_compose_project(tmp_path):
    environment = {**_fake_docker(tmp_path), "FAKE_FOREIGN_PROJECT": "1"}
    wrapper = _wrapper(tmp_path, "codex-test")
    completed = subprocess.run(
        [str(wrapper), "run", str(RUNS / "carla_phantom.yaml"), "--dry-run"],
        capture_output=True, text=True, env=environment, check=False,
    )
    assert completed.returncode != 0
    assert "checkout" in completed.stderr
    assert not any("up" in call or "exec" in call for call in _docker_calls(tmp_path))


def test_avsec_down_skips_absent_local_services(tmp_path):
    environment = {**_fake_docker(tmp_path), "FAKE_TRAFFIC": "1"}
    wrapper = _wrapper(tmp_path, "codex-test")
    completed = subprocess.run(
        [str(wrapper), "down", str(RUNS / "nurec_stop_sign_patch_alpamayo_2601.yaml")],
        capture_output=True, text=True, env=environment, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    calls = _docker_calls(tmp_path)
    assert any("down" in call for call in calls)
    assert not any("stop" in call for call in calls)


def test_avsec_down_refuses_foreign_local_service(tmp_path):
    environment = {**_fake_docker(tmp_path), "FAKE_FOREIGN_SERVICE": "1"}
    wrapper = _wrapper(tmp_path, "codex-test")
    completed = subprocess.run(
        [str(wrapper), "down", str(RUNS / "nurec_stop_sign_patch_alpamayo_2601.yaml")],
        capture_output=True, text=True, env=environment, check=False,
    )
    assert completed.returncode != 0
    assert "not owned" in completed.stderr
    assert not any("stop" in call or "down" in call for call in _docker_calls(tmp_path))


def test_avsec_down_reports_service_inspection_failure(tmp_path):
    environment = {**_fake_docker(tmp_path), "FAKE_INSPECT_FAILURE": "1"}
    wrapper = _wrapper(tmp_path, "codex-test")
    completed = subprocess.run(
        [str(wrapper), "down", str(RUNS / "nurec_stop_sign_patch_alpamayo_2601.yaml")],
        capture_output=True, text=True, env=environment, check=False,
    )
    assert completed.returncode != 0
    assert "unable to inspect service container" in completed.stderr
    assert not any("stop" in call or "down" in call for call in _docker_calls(tmp_path))
