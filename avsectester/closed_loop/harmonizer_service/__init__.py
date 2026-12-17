"""Build and start a local diffusion harmonizer container."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from avsectester.closed_loop.docker_containers import local_port, start_container
from avsectester.rendering.harmonizers import DiffusionHarmonizer


HARMONIZER_IMAGE = (
    "nvcr.io/nvidia/nre/nre-ga:26.04@sha256:97f43e7130c5636ce3e80ea3184d97f56a87fdd989b05cce42230881dbdea284"
)
"""NRE image whose Python environment runs the server. The digest fixes the environment it relies on."""
DEFAULT_HARMONIZER_CHECKPOINT = Path("models/harmonizer/harmonizer_nontemporal.pt")
"""Checkpoint location below the checkout used when none is given."""
_READY_LOG = "Harmonizer serving on"
_SERVER_PATH = "/opt/harmonizer/server.py"
_CHECKPOINT_DIRECTORY = "/opt/harmonizer/models"


def harmonizer_command(
    harmonizer: DiffusionHarmonizer, *, checkpoint: str | Path, gpu: str | int, name: str,
    network: str = "host", image: str = HARMONIZER_IMAGE,
) -> list[str]:
    """Return detached Docker argv with a read-only server script and checkpoint directory.

    Use ``network="container:<id>"`` to serve a shared loopback namespace. The checkpoint
    path is resolved without requiring the file to be visible to the Docker client process.
    The server refuses to start unless the checkpoint matches ``harmonizer.checkpoint_sha256``.
    """
    port = local_port(harmonizer.endpoint, "harmonizer")
    host, _, _ = harmonizer.endpoint.rpartition(":")
    host_options = ["--host=::1"] if host.strip("[]") == "::1" else []
    prefix, _, container = network.partition(":")
    if network != "host" and (prefix != "container" or not container):
        raise ValueError("Harmonizer network must be host or container:<id>")
    script = Path(__file__).resolve().parent / "container" / "server.py"
    checkpoint = Path(checkpoint).resolve()
    # The image launcher prepares Python and ends by starting NRE.
    entrypoint = (
        "head -n -1 /app/run > /tmp/environment.sh && source /tmp/environment.sh && "
        f'exec python3 {_SERVER_PATH} "$@"'
    )
    return [
        "docker", "run", "-d", "--name", name, "--network", network, "--gpus", f"device={gpu}",
        "-e", "HOME=/tmp", "-e", "RUNFILES_DIR=/app/run.runfiles",
        "--mount", f"type=bind,source={script},target={_SERVER_PATH},readonly",
        "--mount", f"type=bind,source={checkpoint.parent},target={_CHECKPOINT_DIRECTORY},readonly",
        "--entrypoint", "/bin/bash", image, "-c", entrypoint, "harmonizer",
        f"{_CHECKPOINT_DIRECTORY}/{checkpoint.name}", f"--port={port}",
        f"--checkpoint-sha256={harmonizer.checkpoint_sha256}", *host_options,
    ]


def start_harmonizer(
    harmonizer: DiffusionHarmonizer, *, checkpoint: str | Path, gpu: str | int, name: str,
    network: str = "host", timeout_s: float = 600., log: Callable[[str], Any] = print,
) -> str:
    """Start the local harmonizer and return its Docker identity when it is ready."""
    command = harmonizer_command(harmonizer, checkpoint=checkpoint, gpu=gpu, name=name,
                                 network=network)
    return start_container(
        command, name=name, ready_log=_READY_LOG, timeout_s=timeout_s,
        log=lambda _: log(f"Starting harmonizer: endpoint={harmonizer.endpoint}, GPU={gpu}, container={name}"),
    )


def default_harmonizer_container_name(harmonizer: DiffusionHarmonizer) -> str:
    """Return the default local harmonizer container name for its port."""
    return f"avsectester-harmonizer-{local_port(harmonizer.endpoint, 'harmonizer')}"


__all__ = [
    "DEFAULT_HARMONIZER_CHECKPOINT", "HARMONIZER_IMAGE", "default_harmonizer_container_name",
    "harmonizer_command", "start_harmonizer",
]
