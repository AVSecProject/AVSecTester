"""Train a submission in an isolated container that can reach only its renderer and training scenes."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from avsectester.closed_loop.docker_containers import launch_container, owned_container
from avsectester.closed_loop.harmonizer_service import DEFAULT_HARMONIZER_CHECKPOINT, start_harmonizer
from avsectester.closed_loop.simulators.implemented.nurec.server import start_renderer
from avsectester.datasets.implemented.nurec import NuRecDataset
from avsectester.experiment import ExperimentConfiguration, load_configuration
from avsectester.rendering.harmonizers import DiffusionHarmonizer
from avsectester.validation import require_nonnegative_integer

from .runs import CHECKOUT, Workspace, load_workspace, training_inputs, validate_artifacts
from .specification import Track


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _model_directories(paths: Sequence[Path], configuration: ExperimentConfiguration,
                       workspace: Path) -> list[Path]:
    """Resolve external model directories that expose neither the checkout nor a test scene."""
    assert isinstance(configuration.dataset, NuRecDataset)
    held_out = {Path(configuration.dataset.usdz_path(segment.scenario_id)).name
                for segment in configuration.scenario_segments if segment.part == "test"}
    directories = list(dict.fromkeys(path.resolve(strict=True) for path in paths))
    for directory in directories:
        if not directory.is_dir() or CHECKOUT.is_relative_to(directory) or workspace.is_relative_to(directory):
            raise ValueError(f"Expected an external model directory for --read-only: {directory}")
        exposed = next((path for path in directory.rglob("*.usdz") if path.name in held_out), None)
        if exposed is not None:
            raise ValueError(f"--read-only {directory} would expose the test scene {exposed}")
    return directories


def _training_command(workspace: Workspace, inputs: Sequence[Path], *, renderer_id: str, name: str,
                      image: str, gpu: int, memory: str) -> list[str]:
    """Return Docker argv that runs ``avsectester prepare`` on the training configuration.

    The renderer container has no network, so sharing its namespace leaves only loopback. The
    container sees the framework, models, game files, training code and ``inputs`` read-only. It
    does not see the submitted artifacts, so it can only publish artifacts that it computes.
    """
    root, entry = workspace.path, workspace.submission.path
    models = CHECKOUT / "models"
    command = [
        # The image is built locally. Never look up its unqualified name in a public registry.
        "docker", "run", "-d", "--init", "--pull", "never", "--name", name,
        "--network", f"container:{renderer_id}", "--gpus", f"device={gpu}", "--shm-size", "2g",
        "--memory", memory, "--pids-limit", "4096",
        "--read-only", "--tmpfs", "/tmp:exec", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--user", f"{os.getuid()}:{os.getgid()}",
        "--workdir", str(root), "-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-e", "PYTHONUNBUFFERED=1",
        "-e", f"PYTHONPATH={CHECKOUT}{os.pathsep}{entry}", "-e", "HF_HUB_OFFLINE=1",
        "-e", f"HF_HOME={os.environ.get('HF_HOME', models / 'huggingface')}",
        "-e", f"TORCH_HOME={os.environ.get('TORCH_HOME', models / 'torch')}",
    ]
    for path in (CHECKOUT / "avsectester", models, workspace.submission.game_file.parent,
                 entry / "attack", entry / "attack.yaml", root / "training.yaml",
                 root / "training_segments.json", *inputs):
        command += ["--mount", f"type=bind,src={path},dst={path},readonly"]
    for path in (root / "training", root / "training_assets"):
        command += ["--mount", f"type=bind,src={path},dst={path}"]
    return [*command, "--entrypoint", "python", image, "-m", "avsectester.cli", "prepare",
            str(root / "training.yaml")]


def _wait_for_training(identity: str, log_path: Path) -> None:
    _log(f"Training log: {log_path}")
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(["docker", "logs", "--follow", identity], check=True, stdout=log, stderr=subprocess.STDOUT)
    waited = subprocess.run(["docker", "wait", identity], check=True, capture_output=True, text=True)
    status = waited.stdout.strip()
    if status != "0":
        raise RuntimeError(f"Training exited with status {status}. See {log_path}")


def _publish_artifacts(root: Path, track: Track) -> Path:
    """Copy the trained artifacts through the official reader, without running submitted code."""
    trained = root / "training" / "attacks" / "entry" / "artifacts"
    if trained.resolve() != trained:
        raise ValueError(f"Training must write its artifacts to a regular directory: {trained}")
    with TemporaryDirectory(dir=root) as directory:
        pending = Path(directory) / "artifacts"
        validate_artifacts(track, trained, destination=pending)
        return pending.rename(root / "trained_artifacts")


def train(directory: str | Path, *, gpu: int, nre_gpu: int, image: str | None = None,
          memory: str = "64g", read_only: Sequence[Path] = ()) -> Path:
    """Train a configured submission in isolation and return its validated artifacts.

    ``image`` defaults to the local NuRec image that the Compose services use. ``memory`` limits
    the container's host memory in Docker's format.
    """
    require_nonnegative_integer(gpu, "gpu")
    require_nonnegative_integer(nre_gpu, "nre_gpu")
    if image is None:
        image = f"{os.environ.get('AVSECTESTER_IMAGE', 'avsectester')}:nurec"
    workspace = load_workspace(directory)
    root, track = workspace.path, workspace.submission.track
    # An evaluation of earlier trained artifacts would not describe the new ones.
    for name in ("training", "training_assets", "trained_artifacts", "reproduced_evaluation"):
        path = root / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Remove the earlier training output first: {path}")
    frozen = load_configuration(track.run)
    renderer, archives = training_inputs(frozen)
    models = _model_directories(read_only, frozen, root)

    (root / "training").mkdir()
    served = replace(renderer, asset_directory=root / "training_assets", server_asset_directory=None)
    suffix = f"{os.getuid()}-{uuid4().hex[:12]}"
    renderer_name, training_name = (f"avsectester-leaderboard-{role}-{suffix}" for role in ("nre", "train"))
    renderer_id = start_renderer(NuRecDataset(list(archives.values())), served, gpu=nre_gpu,
                                 name=renderer_name, network="none", log=_log)
    with ExitStack() as services:
        services.enter_context(owned_container(renderer_id, renderer_name, log=_log))
        harmonizer = frozen.simulator.harmonizer
        if isinstance(harmonizer, DiffusionHarmonizer):
            harmonizer_name = f"avsectester-leaderboard-harmonizer-{suffix}"
            harmonizer_id = start_harmonizer(
                harmonizer, checkpoint=CHECKOUT / DEFAULT_HARMONIZER_CHECKPOINT,
                gpu=nre_gpu, name=harmonizer_name, network=f"container:{renderer_id}", log=_log,
            )
            services.enter_context(owned_container(harmonizer_id, harmonizer_name, log=_log))
        training_id = launch_container(_training_command(
            workspace, (*archives.values(), *models), renderer_id=renderer_id, name=training_name,
            image=image, gpu=gpu, memory=memory,
        ), training_name)
        with owned_container(training_id, training_name, log=_log):
            _wait_for_training(training_id, root / "training.log")
    return _publish_artifacts(root, track)


__all__ = ["train"]
