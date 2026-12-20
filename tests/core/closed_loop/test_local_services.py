"""Service commands and lifecycle use real configurations and a shared Docker boundary."""
import json
import os
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socket import socket
from threading import Thread

import pytest

from avsectester.closed_loop.local_services import local_services
from avsectester.closed_loop.simulators.implemented.carla import CarlaSimulator
from avsectester.closed_loop.simulators.implemented.nurec import AlpaSimTraffic, NuRecRenderer, NuRecSimulator
from avsectester.datasets.implemented.nurec import NuRecDataset
from avsectester.rendering import DiffusionHarmonizer
from tests.fakes import MemoryDataset, NuRecRpcBoundary, TrafficServiceBoundary, docker_process_boundary


def scene_copy(archive, destination, scene_id):
    """Copy a NuRec archive under a new path and scene ID."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source, zipfile.ZipFile(destination, "w") as copy:
        for name in source.namelist():
            content = source.read(name)
            if name in {"rig_trajectories.json", "sequence_tracks.json"}:
                content = content.decode().replace('"scene"', f'"{scene_id}"')
                content = content.replace("@scene", f"@{scene_id}").encode()
            copy.writestr(name, content)
    return destination


@pytest.fixture
def docker_boundary(tmp_path, monkeypatch):
    return docker_process_boundary(tmp_path, monkeypatch)


@pytest.fixture
def service_configuration(nurec_usdz_path, docker_boundary, monkeypatch, tmp_path):
    state, _calls = docker_boundary
    boundary = NuRecRpcBoundary(service_container=state / "nre").install(monkeypatch)
    simulator = NuRecSimulator(NuRecRenderer(
        cameras=["front"], asset_directory=tmp_path / "assets"), time_step=.1, depth="none",
                               physics_update_mode="none", route_generator="none")
    monkeypatch.setenv("AVSECTESTER_HOST_GPU", "3")
    return NuRecDataset([nurec_usdz_path]), simulator, boundary


def test_local_services(service_configuration, docker_boundary, monkeypatch, tmp_path):
    dataset, simulator, boundary = service_configuration
    state, calls = docker_boundary
    archive = Path(dataset.usdz_paths[0])
    second = scene_copy(archive, tmp_path / "scenes" / "second-scene.usdz", "second-scene")
    dataset = NuRecDataset([archive, second])
    boundary.available_scenes = ("scene", "second-scene")
    messages = []
    with local_services(dataset, simulator, nre_name="nre", log=messages.append):
        assert (state / "nre").exists()
    assert not (state / "nre").exists()
    launch = next(json.loads(row) for row in calls.read_text().splitlines()
                  if json.loads(row)[0] == "run")
    assert launch[5:] == [
        "-d", "--name", "nre",
        "--network", "host", "--gpus", "device=3", "-e", "HOME=/tmp",
        "-v", f"{archive.resolve()}:/mnt/nre-data/{archive.name}:ro",
        "-v", f"{second.resolve()}:/mnt/nre-data/{second.name}:ro",
        "-v", f"{simulator.renderer.asset_directory.resolve()}:{simulator.renderer.asset_directory.resolve()}:ro",
        "--entrypoint", "/app/internal/scripts/pycena/runtime/pycena_nrm_full",
        "nvcr.io/nvidia/nre/nre-ga:26.04", "serve-grpc", "--host=0.0.0.0",
        "--port=50051", "--artifact-glob=/mnt/nre-data/*.usdz", "--cache-size=2",
        "--enable-editing-actors",
    ]
    assert any("Starting NRE" in text for text in messages)
    assert any("Stopped and removed NRE" in text for text in messages)

    external_mount = NuRecSimulator(NuRecRenderer(
        cameras=["front"], asset_directory=tmp_path / "assets",
        server_asset_directory="/server/assets"), time_step=.1, depth="none",
        physics_update_mode="none", route_generator="none")
    with local_services(dataset, external_mount, nre_name="nre", log=messages.append):
        assert (state / "nre").exists()
    launches = [json.loads(row) for row in calls.read_text().splitlines()
                if json.loads(row)[0] == "run"]
    assert f"{(tmp_path / 'assets').resolve()}:/server/assets:ro" in launches[-1]
    assert not (state / "nre").exists()

    (state / "nre").write_text("true")
    messages.clear()
    with local_services(dataset, simulator, nre_name="nre", log=messages.append):
        pass
    assert (state / "nre").exists() and messages == ["Reusing NRE: endpoint=127.0.0.1:50051"]
    boundary.available_scenes = ("other-scene",)
    with pytest.raises(ValueError, match="missing dataset scenes: scene"):
        with local_services(dataset, simulator, nre_name="nre", log=messages.append):
            pass
    assert (state / "nre").exists()
    (state / "nre").unlink()
    boundary.available_scenes = ("scene", "second-scene")
    monkeypatch.setenv("AVSECTESTER_HOST_GPU", "all")
    with pytest.raises(ValueError, match="service GPU explicitly"):
        with local_services(dataset, simulator, nre_name="nre", log=messages.append):
            pass


def test_local_services_configuration_errors(service_configuration, tmp_path):
    dataset, simulator, _boundary = service_configuration
    invalid = NuRecSimulator(
        NuRecRenderer(endpoint="remote.invalid:50051", cameras=["front"]), time_step=.1,
        depth="none", physics_update_mode="none", route_generator="none")
    with pytest.raises(ValueError, match="local endpoint"):
        with local_services(dataset, invalid, nre_name="nre"):
            pytest.fail("invalid service configuration started")

    archive = Path(dataset.usdz_paths[0])
    second = scene_copy(archive, tmp_path / "another" / archive.name, "second-scene")
    duplicate = NuRecDataset([archive, second])
    with pytest.raises(ValueError, match="filenames must be unique"):
        with local_services(duplicate, simulator, nre_name="nre"):
            pytest.fail("duplicate archive names accepted")


def test_local_services_cleanup(service_configuration, docker_boundary, monkeypatch):
    dataset, simulator, _boundary = service_configuration
    state, _calls = docker_boundary
    with pytest.raises(RuntimeError, match="experiment failed"):
        with local_services(dataset, simulator, nre_name="nre", log=lambda text: None):
            raise RuntimeError("experiment failed")
    assert not (state / "nre").exists()

    messages = []
    with local_services(dataset, simulator, nre_name="nre", log=messages.append):
        monkeypatch.setenv("DOCKER_MODE", "stop-fail")
    assert any("Unable to stop NRE" in text for text in messages)
    monkeypatch.setenv("DOCKER_MODE", "ready")
    with pytest.raises(RuntimeError, match="original") as caught:
        with local_services(dataset, simulator, nre_name="nre", log=messages.append):
            monkeypatch.setenv("DOCKER_MODE", "stop-fail")
            raise RuntimeError("original")
    assert any("Unable to stop NRE" in note for note in caught.value.__notes__)
    monkeypatch.setenv("DOCKER_MODE", "ready")


def test_local_services_with_traffic(nurec_usdz_path, docker_boundary, tmp_path, monkeypatch):
    pytest.importorskip("alpasim_grpc.v0.traffic_pb2")
    state, calls = docker_boundary
    monkeypatch.setenv("AVSECTESTER_HOST_GPU", "1")
    with TrafficServiceBoundary(service_container=state / "traffic") as service:
        NuRecRpcBoundary(service_container=state / "nre").install(
            monkeypatch, passthrough_endpoints=(service.endpoint,))
        dataset = NuRecDataset([nurec_usdz_path])
        simulator = NuRecSimulator(NuRecRenderer(cameras=["front"]), time_step=.1, depth="none",
                                   physics_update_mode="none", route_generator="none",
                                   traffic=AlpaSimTraffic(endpoint=service.endpoint))
        with pytest.raises(ValueError, match="--trafficsim-models"):
            with local_services(dataset, simulator, nre_name="nre", trafficsim_name="traffic",
                                log=lambda text: None):
                pass
        assert not (state / "nre").exists()

        models = tmp_path / "models"
        models.mkdir()
        messages = []

        def report(text):
            if "Stopped and removed trafficsim" in text:
                assert (state / "nre").exists()
            messages.append(text)

        with local_services(dataset, simulator, nre_name="nre", trafficsim_name="traffic",
                            trafficsim_models=models, log=report):
            assert (state / "nre").exists() and (state / "traffic").exists()
        assert not (state / "nre").exists() and not (state / "traffic").exists()
        assert any("Starting trafficsim" in text for text in messages)
        assert any("Stopped and removed trafficsim" in text for text in messages)
        launch = next(json.loads(row) for row in calls.read_text().splitlines()
                      if json.loads(row)[0] == "run" and "catk_trafficsim_server" in row)
        archive = Path(dataset.usdz_paths[0])
        label_index = launch.index("--label") + 1
        launch[label_index] = "avsectester.service-owner=<uuid>"
        assert launch == [
            "run", "--label", "avsectester.service-owner=<uuid>",
            "--label", f"avsectester.service-user={os.getuid()}", "-d", "--name", "traffic",
            "--network", "host", "--gpus", "device=1", "-e", "HOME=/tmp",
            "-v", f"{archive.resolve()}:/mnt/nre-data/{archive.name}:ro",
            "-v", f"{models.resolve()}:/mnt/trafficsim-models:ro",
            "-e", "OMP_NUM_THREADS=1", "-e", "MKL_NUM_THREADS=1",
            "--entrypoint", "catk_trafficsim_server", "avsectester:trafficsim",
            f"server.port={service.endpoint.rsplit(':', 1)[1]}",
            "catk.loader.usdz_folder=/mnt/nre-data", "catk.loader.prediction_steps=15",
            "hydra.run.dir=/tmp/trafficsim-hydra",
        ]

        (state / "nre").write_text("true")
        with local_services(dataset, simulator, nre_name="nre", trafficsim_name="traffic",
                            trafficsim_models=models, log=report):
            assert (state / "traffic").exists()
        assert (state / "nre").exists() and not (state / "traffic").exists()

        (state / "traffic").write_text("true")
        messages.clear()
        with local_services(dataset, simulator, nre_name="nre", trafficsim_name="traffic",
                            log=messages.append):
            pass
        assert all(text.startswith("Reusing") for text in messages)
        assert (state / "nre").exists() and (state / "traffic").exists()


def test_local_services_starts_harmonizer(docker_boundary, tmp_path):
    state, _ = docker_boundary
    with socket() as port_reservation:
        port_reservation.bind(("127.0.0.1", 0))
        port = port_reservation.getsockname()[1]
        simulator = CarlaSimulator({}, harmonizer=DiffusionHarmonizer(f"127.0.0.1:{port}"))
        dataset = MemoryDataset()
        with pytest.raises(ValueError, match="requires --harmonizer-checkpoint"):
            with local_services(dataset, simulator, harmonizer_gpu=1):
                pytest.fail("Started without a checkpoint")
        checkpoint = tmp_path / "harmonizer.pt"
        name = f"avsectester-harmonizer-{port}"
        messages = []
        with pytest.raises(RuntimeError, match="experiment failed"):
            with local_services(dataset, simulator, harmonizer_checkpoint=checkpoint,
                                harmonizer_gpu=1, log=messages.append):
                assert (state / name).exists()
                raise RuntimeError("experiment failed")
    assert not (state / name).exists()
    assert messages == [
        f"Starting harmonizer: endpoint=127.0.0.1:{port}, GPU=1, container={name}",
        f"Stopped and removed harmonizer container: {name}",
    ]


def test_local_services_reuses_harmonizer(docker_boundary):
    served = "0" * 64

    class ReadyService(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"checkpoint_sha256": served}).encode()
            self.send_response(200 if self.path == "/status" else 404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    _, calls = docker_boundary
    with HTTPServer(("127.0.0.1", 0), ReadyService) as server:
        endpoint = f"127.0.0.1:{server.server_port}"
        messages = []
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            matching = CarlaSimulator({}, harmonizer=DiffusionHarmonizer(endpoint, checkpoint_sha256=served))
            with local_services(MemoryDataset(), matching, log=messages.append):
                assert messages == [f"Reusing harmonizer: endpoint={endpoint}"]
            other = CarlaSimulator({}, harmonizer=DiffusionHarmonizer(endpoint))
            with pytest.raises(ValueError, match=f"serves checkpoint {served}"):
                with local_services(MemoryDataset(), other, log=messages.append):
                    pytest.fail("Reused a service with other weights")
        finally:
            server.shutdown()
            worker.join()
    assert not calls.exists()
