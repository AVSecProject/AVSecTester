"""The CLI runs and evaluates actual in-memory experiments through YAML configuration."""

from dataclasses import replace
import json
from itertools import pairwise
import logging
from math import dist
import os
from pathlib import Path
import shlex
from shutil import copyfile
from socket import socket
import subprocess
import sys

import pytest
from typer.testing import CliRunner
import yaml

from avsectester import __version__
from avsectester.datasets.implemented.carla import CarlaDataset
from avsectester.datasets.implemented.nurec import NuRecDataset
from avsectester.experiment import ExperimentResult, PreparedExperiment, load_configuration
from avsectester.logging_config import configure_logging
from avsectester.segments import ScenarioSegment, load_segments
from avsectester.selection import SegmentSelector
from avsectester.type_paths import configuration_value
import avsectester.cli as cli
from tests.fakes import (
    CarlaNativeBoundary, MemoryDataset, MinimalAttack, NuRecRpcBoundary, TrafficServiceBoundary, dataset_segments,
    docker_process_boundary, write_test_segments,
)


runner = CliRunner()


class ServiceCheckingSelector(SegmentSelector):
    """Select a short interval inside an active service scope."""

    def __init__(self, service_state: Path, fail: bool = False):
        self.service_state, self.fail = Path(service_state), fail

    def select(self, view):
        assert self.service_state.is_file(), "The required service is not running"
        if self.fail:
            raise RuntimeError("synthetic selection failure")
        return (ScenarioSegment(view.scenario_id, view.frames[0], view.frames[1]),)


class OfflineFailureAttack(MinimalAttack):
    """Fail or interrupt while the experiment generates its offline output."""

    def __init__(self, interrupt=False):
        super().__init__()
        self.interrupt = interrupt

    def run_offline(self, context):
        if self.interrupt:
            raise KeyboardInterrupt
        raise RuntimeError("Offline inputs are unavailable")


def test_segments_select(tmp_path):
    config = tmp_path / "selection.yaml"
    config.write_text(yaml.safe_dump({
        "dataset": {"type": "tests.fakes:MemoryDataset"},
        "simulator": {"type": "tests.fakes:MemorySimulator"},
        "selector": {"type": "WindowSelector", "options": {"decision_steps": 2}},
    }))
    output = tmp_path / "selected.json"
    args = ["segments", "select", str(config), "--output", str(output)]
    completed = runner.invoke(cli.app, args)
    assert completed.exit_code == 0, completed.output
    assert "all: 1 scenarios, 3 segments" in completed.output
    assert [item.start.position for item in load_segments(output).segments] == [0, 2, 4]
    repeated = runner.invoke(cli.app, args)
    assert repeated.exit_code == 2 and "already exists" in repeated.output


def write_configuration(directory, *, output="results", world=None):
    directory.mkdir(parents=True, exist_ok=True)
    dataset = MemoryDataset()
    write_test_segments(directory / "segments.json", dataset, dataset_segments(dataset))
    specification = {
        "dataset": {"type": "tests.fakes:MemoryDataset"},
        "simulator": {"type": "tests.fakes:MemorySimulator"},
        "avstack": {"type": "tests.fakes:ConstantAVStack"},
        "attacks": {"probe": {"type": "tests.fakes:MinimalAttack"}},
        "segments": "segments.json",
        "runs": {"output": output},
    }
    if world is not None:
        specification["runs"]["environment"] = {"world": world}
    path = directory / "experiment.yaml"
    path.write_text(yaml.safe_dump(specification))
    return path


def test_run(tmp_path):
    path = write_configuration(tmp_path)
    completed = runner.invoke(cli.app, ["run", str(path)])
    assert completed.exit_code == 0, completed.output
    output = tmp_path / "results"
    assert (output / "prepared.json").is_file()
    assert (output / "evaluation/report.json").is_file()
    assert (output / "evaluation/runs.csv").is_file()
    assert list((output / "evaluation/plots").glob("*.png"))
    assert str(output / "offline_report.html") in completed.output
    assert str(output / "evaluation_report.html") in completed.output
    assert (output / "offline_report.html").is_file()
    assert (output / "evaluation_report.html").is_file()
    assert str(output) in completed.output
    assert "preparing 1 attack(s)" in completed.output
    assert "decision step" in completed.output
    report = (output / "evaluation/report.json").read_bytes()
    repeated = runner.invoke(cli.app, ["run", str(path)])
    assert repeated.exit_code == 2 and "already exists" in repeated.output
    assert (output / "evaluation/report.json").read_bytes() == report

    invalid_path = tmp_path / "invalid.yaml"
    invalid_path.write_text("unknown_setting: true\n")
    invalid = runner.invoke(cli.app, ["run", str(invalid_path)])
    assert invalid.exit_code == 2 and "Configuration error" in invalid.output

    failure_path = write_configuration(tmp_path / "repeated-failure")
    failure_spec = yaml.safe_load(failure_path.read_text())
    failure_spec["simulator"]["options"] = {"can_repeat_runs": True}
    failure_spec["runs"].update(repeats=2, treatments=[
        {"name": "clean"},
        {"name": "broken", "attack_name": "probe", "environment": {"world": {"fail": True}}},
    ])
    failure_path.write_text(yaml.safe_dump(failure_spec))
    failed = runner.invoke(cli.app, ["run", str(failure_path)])
    assert failed.exit_code == 1, failed.output
    for repeat in (0, 1):
        destination = failure_path.parent / f"results/runs/segment-00000/seed-0/repeat-{repeat}/broken"
        assert f"Failed run: {destination}: RuntimeError: memory simulation failed" in failed.output


def test_command_logging_is_idempotent_and_respects_level(monkeypatch):
    package_logger = logging.getLogger("avsectester")
    original_level = package_logger.level
    original_propagate = package_logger.propagate
    try:
        monkeypatch.setenv("AVSECTESTER_LOG_LEVEL", "DEBUG")
        configure_logging()
        handlers = tuple(package_logger.handlers)
        assert package_logger.level == logging.DEBUG
        assert package_logger.propagate is False
        configure_logging()
        assert tuple(package_logger.handlers) == handlers
        monkeypatch.setenv("AVSECTESTER_LOG_LEVEL", "WARNING")
        configure_logging()
        assert package_logger.level == logging.WARNING
        assert tuple(package_logger.handlers) == handlers
    finally:
        package_logger.setLevel(original_level)
        package_logger.propagate = original_propagate


def test_visualize_saved_run(tmp_path):
    path = write_configuration(tmp_path)
    specification = yaml.safe_load(path.read_text())
    specification["runs"]["recording"] = {"sensor_ids": ["front"]}
    path.write_text(yaml.safe_dump(specification))
    completed = runner.invoke(cli.app, ["run", str(path)])
    assert completed.exit_code == 0, completed.output
    configuration = load_configuration(path)
    result = ExperimentResult.load(tmp_path / "results", configuration)
    output = tmp_path / "visuals"
    subprocess.run(
        [sys.executable, "-m", "scripts.visualization.animate_runs", str(path),
         "--output", str(output)],
        capture_output=True, text=True, check=True,
    )
    files = tuple(path for path in output.rglob("*") if path.is_file())
    assert len(files) == 2 * len(result.runs)
    assert {path.suffix for path in files} == {".gif", ".png"}
    assert {path.parent.name for path in files} == {"clean", "probe"}
    assert all(path.is_file() for path in files)
    help_result = subprocess.run(
        [sys.executable, "-m", "scripts.visualization.animate_runs", "--help"],
        capture_output=True, text=True, check=True,
    )
    assert "--fps" in help_result.stdout


def test_run_prepared(tmp_path):
    path = write_configuration(tmp_path)
    prepared = runner.invoke(cli.app, ["prepare", str(path)])
    assert prepared.exit_code == 0, prepared.output
    output = tmp_path / "results"
    assert (output / "prepared.json").is_file()
    assert (output / "offline_report.html").is_file()
    assert not (output / "runs").exists() and not (output / "evaluation").exists()
    resumed = runner.invoke(cli.app, ["prepare", str(path), "--resume"])
    assert resumed.exit_code == 0, resumed.output
    second_path = write_configuration(tmp_path / "reused", world={"weather": "rain"})
    second_configuration = yaml.safe_load(second_path.read_text())
    second_configuration["segments"] = str(tmp_path / "segments.json")
    second_configuration["runs"]["seeds"] = [1]
    second_path.write_text(yaml.safe_dump(second_configuration))
    mismatched_seed = runner.invoke(cli.app, ["run", str(second_path), "--prepared", str(output)])
    assert mismatched_seed.exit_code == 2, mismatched_seed.output
    assert "preparation configuration differs" in mismatched_seed.output
    second_configuration["runs"]["seeds"] = [0, 1]
    second_path.write_text(yaml.safe_dump(second_configuration))
    mismatched_environment = runner.invoke(cli.app, ["run", str(second_path), "--prepared", str(output)])
    assert mismatched_environment.exit_code == 2, mismatched_environment.output
    second_configuration["runs"].pop("environment")
    second_path.write_text(yaml.safe_dump(second_configuration))
    reused = runner.invoke(cli.app, ["run", str(second_path), "--prepared", str(output)])
    assert reused.exit_code == 0, reused.output
    assert (tmp_path / "reused/results/prepared.json").read_bytes() == (output / "prepared.json").read_bytes()


def test_prepare_resume_adds_an_origin_reference(tmp_path, monkeypatch, carla_dataset):
    CarlaNativeBoundary().install(monkeypatch, None)
    recipe = carla_dataset.native("scene")
    ego = {**recipe.scenario["ego"], "blueprint_attributes": {"role_name": "hero", "ros2_ackermann_control": True}}
    dataset = CarlaDataset({"scene": replace(recipe, scenario={**recipe.scenario, "ego": ego})})
    write_test_segments(tmp_path / "segments.json", dataset, dataset_segments(dataset, max_segments=1))
    path = tmp_path / "experiment.yaml"
    specification = {
        "dataset": {"type": "CarlaDataset", "options": {"recipes": configuration_value(
            {"scene": dataset.native("scene")})}},
        "simulator": {"type": "CarlaSimulator", "options": {
            "client": {"rate": 10}, "ground_settle_s": 0., "camera_warmup_s": 0., "ego_control": "ros2",
            "realtime_factor": 1000.}},
        "avstack": {"type": "ExternalAVStack"}, "segments": "segments.json",
        "attacks": {"probe": {"type": "tests.fakes:MinimalAttack"}},
        "runs": {"treatments": [{"name": "clean"}], "strict": True, "output": "results"},
    }
    for seeds in ([0], [0, 17]):
        specification["runs"]["seeds"] = seeds
        path.write_text(yaml.safe_dump(specification))
        prepared = runner.invoke(cli.app, ["prepare", str(path), "--resume"])
        assert prepared.exit_code == 0, prepared.output
    saved = PreparedExperiment.load(path, tmp_path / "results")
    assert saved.initializations["scene"].keys() == {"0", "17"}


@pytest.mark.parametrize(("interrupt", "code", "message"), [
    pytest.param(False, 1, "Preparation error: RuntimeError: Offline inputs are unavailable", id="failure"),
    pytest.param(True, 130, "Preparation interrupted.", id="interrupt"),
])
def test_prepare_failure(tmp_path, interrupt, code, message):
    path = write_configuration(tmp_path)
    spec = yaml.safe_load(path.read_text())
    spec["attacks"]["probe"] = {"type": f"{__name__}:OfflineFailureAttack", "options": {"interrupt": interrupt}}
    path.write_text(yaml.safe_dump(spec))
    result = runner.invoke(cli.app, ["prepare", str(path)])
    assert result.exit_code == code, result.output
    assert message in result.output
    assert (tmp_path / "results/preparation-progress.json").is_file()
    assert not (tmp_path / "results/prepared.json").exists()


def test_run_resume(tmp_path):
    path = write_configuration(tmp_path)
    completed = runner.invoke(cli.app, ["run", str(path), "--resume"])
    assert completed.exit_code == 0, completed.output
    output = tmp_path / "results"
    manifests = {p: p.read_bytes() for p in (output / "runs").rglob("manifest.json")}
    assert manifests
    resumed = runner.invoke(cli.app, ["run", str(path), "--resume"])
    assert resumed.exit_code == 0, resumed.output
    assert {p: p.read_bytes() for p in manifests} == manifests
    conflicting = runner.invoke(cli.app, ["run", str(path), "--resume", "--prepared", str(output)])
    assert conflicting.exit_code == 2
    assert "--resume and --prepared" in conflicting.output
    configuration = yaml.safe_load(path.read_text())
    configuration["attacks"]["probe"]["options"] = {"assets": [1]}
    path.write_text(yaml.safe_dump(configuration))
    incompatible = runner.invoke(cli.app, ["run", str(path), "--resume"])
    assert incompatible.exit_code == 2 and "configuration differs" in incompatible.output

    file_path = write_configuration(tmp_path / "output-file")
    (file_path.parent / "results").write_text("not a directory")
    invalid = runner.invoke(cli.app, ["run", str(file_path), "--resume"])
    assert invalid.exit_code == 2 and "must be a directory" in invalid.output


def test_evaluate(tmp_path):
    path = write_configuration(tmp_path)
    source = tmp_path / "artifacts"
    MinimalAttack().save_artifacts("user-supplied", source)
    specification = yaml.safe_load(path.read_text())
    specification["artifacts"] = {"probe": source.name}
    path.write_text(yaml.safe_dump(specification))
    missing = runner.invoke(cli.app, ["evaluate", str(path)])
    assert missing.exit_code == 1 and "No saved experiment results" in missing.output
    assert runner.invoke(cli.app, ["run", str(path)]).exit_code == 0
    source.rename(tmp_path / "relocated-artifacts")
    report_path = tmp_path / "results/evaluation/report.json"
    original = json.loads(report_path.read_text())
    evaluated = runner.invoke(cli.app, ["evaluate", str(path)])
    assert evaluated.exit_code == 0, evaluated.output
    assert json.loads(report_path.read_text()) == original

    configuration = yaml.safe_load(path.read_text())
    configuration["attacks"]["probe"]["options"] = {"assets": [1]}
    path.write_text(yaml.safe_dump(configuration))
    incompatible = runner.invoke(cli.app, ["evaluate", str(path)])
    assert incompatible.exit_code == 2 and "configuration differs" in incompatible.output, incompatible.output
    configuration["attacks"]["probe"].pop("options")
    path.write_text(yaml.safe_dump(configuration))
    (tmp_path / "results/prepared.json").write_text("{broken JSON")
    corrupted = runner.invoke(cli.app, ["evaluate", str(path)])
    assert corrupted.exit_code == 1 and "Result load error" in corrupted.output


def test_version():
    completed = runner.invoke(cli.app, ["version"])
    assert completed.exit_code == 0
    assert completed.output.strip() == f"avsectester {__version__}"


def nre_configuration(directory):
    path = write_configuration(directory)
    specification = yaml.safe_load(path.read_text())
    data = directory / "data"
    data.mkdir()
    (data / "scene.usdz").touch()
    specification["dataset"] = {"type": "NuRecDataset", "options": {"dataroot": str(data)}}
    write_test_segments(directory / "nurec-segments.json", NuRecDataset(dataroot=data), ())
    specification["segments"] = "nurec-segments.json"
    specification["simulator"] = {"type": "NuRecSimulator", "options": {
        "depth": "none", "physics_update_mode": "none", "route_generator": "none",
        "renderer": {"type": "avsectester.closed_loop.simulators.implemented.nurec:NuRecRenderer", "options": {
            "endpoint": "127.0.0.1:50152", "asset_directory": str(directory / "assets"),
        }},
    }}
    path.write_text(yaml.safe_dump(specification))
    return path


def test_nre_serve(tmp_path, monkeypatch):
    invalid = write_configuration(tmp_path / "invalid-renderer")
    rejected = runner.invoke(cli.app, ["nre", "serve", str(invalid), "--gpu", "2"])
    assert rejected.exit_code == 2 and "NuRecRenderer" in rejected.output
    path = nre_configuration(tmp_path)
    state, calls = docker_process_boundary(tmp_path, monkeypatch)
    state = state / "avsectester-nre-50152"
    dry = runner.invoke(cli.app, ["nre", "serve", str(path), "--gpu", "2", "--dry-run"])
    assert dry.exit_code == 0, dry.output
    command = shlex.split(dry.output.strip())
    assert command[:4] == ["docker", "run", "-d", "--name"]
    assert command[4] == "avsectester-nre-50152" and "device=2" in command
    assert command[command.index("--network") + 1] == "host"
    isolated = runner.invoke(cli.app, ["nre", "serve", str(path), "--gpu", "2", "--network", "none", "--dry-run"])
    assert isolated.exit_code == 0, isolated.output
    command = shlex.split(isolated.output.strip())
    assert command[command.index("--network") + 1] == "none"
    bad_network = runner.invoke(cli.app, ["nre", "serve", str(path), "--gpu", "2", "--network", "bridge"])
    assert bad_network.exit_code == 2 and "network" in bad_network.output
    assert not calls.exists() and not (tmp_path / "assets").exists()
    served = runner.invoke(cli.app, ["nre", "serve", str(path), "--gpu", "2"])
    assert served.exit_code == 0, served.output
    assert "endpoint=127.0.0.1:50152" in served.output and "scenes=1" in served.output
    assert "Stop it with:" in served.output and state.exists() and (tmp_path / "assets").is_dir()
    assert runner.invoke(cli.app, ["nre", "stop", str(path)]).exit_code == 0
    labels = {"avsectester.service-owner": "0" * 32, "avsectester.service-user": str(os.getuid())}
    previous = {"id": "id-previous", "labels": labels, "running": True}
    state.write_text(json.dumps(previous))
    running = runner.invoke(cli.app, ["nre", "serve", str(path), "--gpu", "2"])
    assert running.exit_code == 1 and "already exists" in running.output
    state.write_text(json.dumps({**previous, "running": False}))
    replaced = runner.invoke(cli.app, ["nre", "serve", str(path), "--gpu", "2"])
    assert replaced.exit_code == 0, replaced.output
    assert "Removed exited NRE container: avsectester-nre-50152" in replaced.output
    assert runner.invoke(cli.app, ["nre", "stop", str(path)]).exit_code == 0
    monkeypatch.setenv("DOCKER_MODE", "exit")
    failed = runner.invoke(cli.app, ["nre", "serve", str(path), "--gpu", "2"])
    assert failed.exit_code == 1 and "startup diagnostic" in failed.output
    assert not state.exists()


def test_nre_stop(tmp_path, monkeypatch):
    path = nre_configuration(tmp_path)
    state, _ = docker_process_boundary(tmp_path, monkeypatch)
    state = state / "owned-nre"
    served = runner.invoke(cli.app, ["nre", "serve", str(path), "--gpu", "1", "--name", "owned-nre"])
    assert served.exit_code == 0, served.output
    # Stopping the renderer only needs its endpoint.
    (tmp_path / "data" / "scene.usdz").unlink()
    (tmp_path / "data").rmdir()
    stopped = runner.invoke(cli.app, ["nre", "stop", str(path), "--name", "owned-nre"])
    assert stopped.exit_code == 0 and "Stopped and removed" in stopped.output
    assert not state.exists()
    missing = runner.invoke(cli.app, ["nre", "stop", str(path), "--name", "owned-nre"])
    assert missing.exit_code == 1 and "No such container" in missing.output
    state = state.with_name("avsectester-nre-50152")
    state.write_text("true")
    default = runner.invoke(cli.app, ["nre", "stop", str(path)])
    assert default.exit_code == 0, default.output
    assert not state.exists()


def traffic_configuration(directory, endpoint="127.0.0.1:6200"):
    path = nre_configuration(directory)
    specification = yaml.safe_load(path.read_text())
    specification["simulator"]["options"]["traffic"] = {
        "type": "avsectester.closed_loop.simulators.implemented.nurec:AlpaSimTraffic",
        "options": {"endpoint": endpoint},
    }
    path.write_text(yaml.safe_dump(specification))
    return path


def test_trafficsim_serve_without_docker(tmp_path, monkeypatch):
    invalid = write_configuration(tmp_path / "invalid-traffic")
    rejected = runner.invoke(cli.app, ["trafficsim", "serve", str(invalid), "--gpu", "2", "--models", str(tmp_path)])
    assert rejected.exit_code == 2 and "AlpaSimTraffic" in rejected.output
    path = traffic_configuration(tmp_path)
    state, calls = docker_process_boundary(tmp_path, monkeypatch)
    models = tmp_path / "uncreated-models"
    monkeypatch.setenv("PATH", "")
    result = runner.invoke(cli.app, [
        "trafficsim", "serve", str(path), "--gpu", "2", "--models", str(models), "--dry-run"])
    assert result.exit_code == 0 and "docker run" in result.output
    assert not calls.exists() and not list(state.iterdir()) and not models.exists()
    models.mkdir()
    unavailable = runner.invoke(cli.app, ["trafficsim", "serve", str(path), "--gpu", "2", "--models", str(models)])
    assert unavailable.exit_code == 1 and "--dry-run" in unavailable.output
    assert "Docker is not available on PATH" in unavailable.output


def test_trafficsim_serve(tmp_path, monkeypatch):
    pytest.importorskip("alpasim_grpc.v0.traffic_pb2")

    models = tmp_path / "models"
    models.mkdir()
    state, _ = docker_process_boundary(tmp_path, monkeypatch)
    state = state / "test-traffic"
    with TrafficServiceBoundary() as service:
        path = traffic_configuration(tmp_path / "configuration", service.endpoint)
        served = runner.invoke(cli.app, ["trafficsim", "serve", str(path), "--gpu", "1",
                                         "--models", str(models), "--name", "test-traffic"])
        assert served.exit_code == 0, served.output
        assert f"endpoint={service.endpoint}" in served.output and "scenes=1" in served.output
        assert "Stop it with:" in served.output and state.exists()
        stopped = runner.invoke(cli.app, ["trafficsim", "stop", str(path), "--name", "test-traffic"])
        assert stopped.exit_code == 0 and not state.exists()
    monkeypatch.setenv("DOCKER_MODE", "exit")
    failed = runner.invoke(cli.app, [
        "trafficsim", "serve", str(path), "--gpu", "1", "--models", str(models), "--name", "test-traffic"])
    assert failed.exit_code == 1 and "startup diagnostic" in failed.output
    assert not state.exists()


def test_trafficsim_stop(tmp_path, monkeypatch):
    path = traffic_configuration(tmp_path)
    state, _ = docker_process_boundary(tmp_path, monkeypatch)
    state = state / "avsectester-trafficsim-6200"
    state.write_text("true")
    # Stopping needs only the traffic endpoint, not live archives or weights.
    (tmp_path / "data" / "scene.usdz").unlink()
    (tmp_path / "data").rmdir()
    stopped = runner.invoke(cli.app, ["trafficsim", "stop", str(path)])
    assert stopped.exit_code == 0 and "Stopped and removed" in stopped.output
    assert not state.exists()
    missing = runner.invoke(cli.app, ["trafficsim", "stop", str(path)])
    assert missing.exit_code == 1 and "No such container" in missing.output
    state = state.with_name("owned-traffic")
    state.write_text("true")
    named = runner.invoke(cli.app, ["trafficsim", "stop", str(path), "--name", "owned-traffic"])
    assert named.exit_code == 0, named.output
    assert not state.exists()


@pytest.fixture
def managed_nurec_cli(tmp_path, monkeypatch, nurec_usdz_path):
    state, calls = docker_process_boundary(tmp_path, monkeypatch)
    state = state / "owned-nre"
    boundary = NuRecRpcBoundary(service_container=state).install(monkeypatch)
    path = nre_configuration(tmp_path / "configuration")
    spec = yaml.safe_load(path.read_text())
    spec["dataset"] = {"type": "NuRecDataset", "options": {"usdz_paths": [str(nurec_usdz_path)]}}
    spec["simulator"]["options"]["object_occlusion"] = "geometry"
    spec["simulator"]["options"]["min_track_duration_s"] = 0
    spec["simulator"]["options"]["renderer"]["options"]["cameras"] = ["front"]
    dataset = NuRecDataset(usdz_paths=[nurec_usdz_path])
    source = path.parent / "selected-nurec-segments.json"
    write_test_segments(source, dataset, dataset_segments(dataset, decision_steps=1, max_segments=1))
    spec["segments"] = source.name
    path.write_text(yaml.safe_dump(spec))
    return path, state, calls, boundary


def test_run_manages_local_services(managed_nurec_cli, monkeypatch):
    path, state, calls, boundary = managed_nurec_cli
    original = path.read_text()
    specification = yaml.safe_load(original)
    specification["segments"] = "segments.json"
    path.write_text(yaml.safe_dump(specification))
    rejected = runner.invoke(cli.app, ["run", str(path), "--nre-gpu", "2", "--nre-name", "owned-nre"])
    assert rejected.exit_code == 2 and "dataset_type" in rejected.output
    assert not calls.exists() and not state.exists()
    path.write_text(original)
    monkeypatch.setenv("AVSECTESTER_HOST_GPU", "all")
    invalid_service = runner.invoke(cli.app, ["run", str(path), "--nre-name", "owned-nre"])
    assert invalid_service.exit_code == 2 and "GPU" in invalid_service.output
    assert not calls.exists() and not state.exists()

    def failed_capture(request, timeout=None):
        raise RuntimeError("synthetic camera failure")

    monkeypatch.setattr(boundary, "render_rgb", failed_capture)
    failed = runner.invoke(cli.app, ["run", str(path), "--nre-gpu", "2", "--nre-name", "owned-nre"])
    assert failed.exit_code == 1, failed.output
    assert "synthetic camera failure" in failed.output and "Failed run" in failed.output
    assert "Starting NRE" in failed.output
    assert (path.parent / "results/evaluation/report.json").is_file()
    assert not state.exists()

    def interrupted_capture(request, timeout=None):
        raise KeyboardInterrupt("synthetic camera interruption")

    monkeypatch.setattr(boundary, "render_rgb", interrupted_capture)
    interrupted = runner.invoke(cli.app, [
        "run", str(path), "--resume", "--nre-gpu", "2", "--nre-name", "owned-nre"])
    assert interrupted.exit_code == 130, interrupted.output
    assert not state.exists()


def test_prepare_manages_local_nre(managed_nurec_cli):
    path, state, calls, _ = managed_nurec_cli
    prepared = runner.invoke(cli.app, [
        "prepare", str(path), "--nre-gpu", "2", "--nre-name", state.name, "--nre-port", "50999",
    ])
    assert prepared.exit_code == 0, prepared.output
    assert "endpoint=127.0.0.1:50999" in prepared.output and '"--port=50999"' in calls.read_text()
    assert "Starting NRE" in prepared.output and "Stopped and removed NRE" in prepared.output
    assert (path.parent / "results/prepared.json").is_file()
    assert not (path.parent / "results/runs").exists()
    assert not state.exists() and "device=2" in calls.read_text()


def test_prepare_manages_local_harmonizer(managed_nurec_cli, tmp_path):
    path, state, calls, _ = managed_nurec_cli
    checkpoint = tmp_path / "model" / "checkpoint.pt"
    with socket() as unused:
        unused.bind(("127.0.0.1", 0))
        port = unused.getsockname()[1]
        command = [
            "prepare", str(path), "--nre-gpu", "2", "--nre-name", state.name,
            "--harmonizer-gpu", "3", "--harmonizer-port", str(port),
            "--harmonizer-checkpoint", str(checkpoint),
        ]
        rejected = runner.invoke(cli.app, command)
        assert rejected.exit_code == 2 and "DiffusionHarmonizer" in rejected.output
        assert not calls.exists()

        spec = yaml.safe_load(path.read_text())
        spec["simulator"]["options"]["harmonizer"] = {"type": "avsectester.rendering:DiffusionHarmonizer"}
        path.write_text(yaml.safe_dump(spec))
        completed = runner.invoke(cli.app, command)

    assert completed.exit_code == 0, completed.output
    assert f"127.0.0.1:{port}" in completed.output
    commands = [json.loads(line) for line in calls.read_text().splitlines()]
    harmonizer = next(args for args in commands
                      if args[0] == "run" and f"avsectester-harmonizer-{port}" in args)
    assert "device=3" in harmonizer
    assert any(f"source={checkpoint.parent}," in argument for argument in harmonizer)


def test_segments_select_manages_local_nre(managed_nurec_cli):
    path, state, calls, _ = managed_nurec_cli
    run = yaml.safe_load(path.read_text())
    selection = {
        "dataset": run["dataset"], "simulator": run["simulator"],
        "selector": {"type": f"{__name__}:ServiceCheckingSelector", "options": {"service_state": str(state)}},
    }
    config = path.with_name("selection.yaml")
    config.write_text(yaml.safe_dump(selection))
    output = path.with_name("new-segments.json")
    completed = runner.invoke(cli.app, [
        "segments", "select", str(config), "--output", str(output), "--nre-gpu", "2", "--nre-name", state.name,
    ])
    assert completed.exit_code == 0, completed.output
    assert "Starting NRE" in completed.output and "Stopped and removed NRE" in completed.output
    assert [segment.decision_steps for segment in load_segments(output).segments] == [1]
    assert not state.exists() and "device=2" in calls.read_text()


@pytest.mark.parametrize(("failure", "code", "message"), [
    pytest.param("unexpected dataset failure", 1, "Preparation validation error:", id="error"),
    pytest.param("interrupt", 130, "Preparation validation interrupted.", id="interrupted"),
])
def test_run_validation_errors(tmp_path, failure, code, message):
    path = write_configuration(tmp_path)
    spec = yaml.safe_load(path.read_text())
    spec["dataset"]["options"] = {"scenarios_error": failure}
    path.write_text(yaml.safe_dump(spec))
    result = runner.invoke(cli.app, ["run", str(path)])
    assert result.exit_code == code, result.output
    assert message in result.output
    assert isinstance(result.exception, SystemExit)


@pytest.fixture
def scenic_generate_args(tmp_path):
    pytest.importorskip("scenic")
    pytest.importorskip("carla")

    map_directory = tmp_path / "maps"
    map_directory.mkdir()
    source = Path(__file__).parent / "maps/fixtures/two_lane_road.xodr"
    copyfile(source, map_directory / source.name)
    program = tmp_path / "road.scenic"
    program.write_text(
        """
model scenic.domains.driving.model
from avsectester.datasets.implemented.carla.scenic_scenarios import extend_straight, route_points

param scenario_map = None
param duration_s = 0
lane = network.lanes[0]
egoPosition = lane.centerline.pointAlongBy(79)
lanes = extend_straight((lane,), egoPosition, 6 * globalParameters.duration_s + 20)
path = route_points(globalParameters.scenario_map, lanes)
ego = new Car at egoPosition,
    with route path,
    with speed Range(4, 6)
npc = new Car at lane.centerline.pointAlongBy(59),
    with route path,
    with speed 6,
    with blueprint "vehicle.tesla.model3"
""", encoding="utf-8",
    )
    template = tmp_path / "template.yaml"
    template.write_text(yaml.safe_dump({
        "time_step": 0.1, "decision_steps": 3,
        "scenario": {
            "client": {"map_name": source.stem},
            "ego": {"type": "CarlaMobileActor", "vehicle": "vehicle.tesla.model3"},
        },
    }), encoding="utf-8")
    output = tmp_path / "dataset.yaml"
    return template, output, [
        "scenic", "generate", str(program), "--template", str(template),
        "--map-directory", str(map_directory), "--count", "2", "--seed", "0",
        "--output", str(output),
    ]


def test_scenic_generate_loads_reproducibly(tmp_path, scenic_generate_args):
    from avsectester.experiment import load_configuration

    _, output, args = scenic_generate_args
    generated = runner.invoke(cli.app, args)
    assert generated.exit_code == 0, generated.output or repr(generated.exception)
    contents = output.read_bytes()
    assert b"pose: [[" in contents and b"route: [[" in contents
    configuration = write_configuration(tmp_path)
    spec = yaml.safe_load(configuration.read_text())
    spec["dataset"] = output.name
    spec["simulator"] = {"type": "CarlaSimulator", "options": {"client": {}}}
    configuration.write_text(yaml.safe_dump(spec))
    dataset = load_configuration(configuration).dataset
    for index in range(2):
        name = f"road-{index:03}"
        start = dataset.scenario_start(name, dataset.frames(name)[0])
        assert len(start.recorded_ego) == 4
        recipe = dataset.native(name)
        assert recipe.metadata["scenic"]["index"] == index
        assert recipe.scenario["ego"]["spawn"] is None
        route = recipe.motion["npc:0"].route
        assert route[0][0] < 100. < route[-1][0]
        assert sum(dist(a, b) for a, b in pairwise(route)) >= 79. + 6. * 0.3 + 20.

    exists = runner.invoke(cli.app, args)
    assert exists.exit_code == 2 and "already exists" in exists.output
    assert output.read_bytes() == contents
    output.rename(tmp_path / "first.yaml")
    repeated = runner.invoke(cli.app, args)
    assert repeated.exit_code == 0, repeated.output or repr(repeated.exception)
    assert output.read_bytes() == contents


def test_scenic_generate_reports_unsatisfiable_program(scenic_generate_args):
    _, output, args = scenic_generate_args
    program = Path(args[2])
    program.write_text(program.read_text(encoding="utf-8") + "require ego.speed > 10\n",
                       encoding="utf-8")
    generated = runner.invoke(cli.app, args)
    assert generated.exit_code == 2, generated.output or repr(generated.exception)
    assert "road.scenic, sample 0: failed to generate scenario" in generated.output
    assert not output.exists()


def test_scenic_generate_rejects_template_npcs(scenic_generate_args):
    template, output, args = scenic_generate_args
    spec = yaml.safe_load(template.read_text())
    spec["scenario"]["npcs"] = []
    template.write_text(yaml.safe_dump(spec))
    generated = runner.invoke(cli.app, args)
    assert generated.exit_code == 2 and "cannot define npcs" in generated.output
    assert not output.exists()
