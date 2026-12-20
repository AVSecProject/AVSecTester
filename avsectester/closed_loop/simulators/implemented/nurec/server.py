"""Build, start, reuse and stop local NuRec renderer and traffic-service containers."""
from __future__ import annotations

from pathlib import Path
from collections.abc import Callable
from typing import Any

from avsectester.closed_loop.docker_containers import (
    local_port, start_container,
)
from avsectester.datasets.implemented.nurec import NuRecDataset
from avsectester.validation import require_positive_integer

from .renderer import NuRecRenderer
from .traffic import AlpaSimTraffic


DEFAULT_NRE_IMAGE = "nvcr.io/nvidia/nre/nre-ga:26.04"
DEFAULT_TRAFFIC_IMAGE = "avsectester:trafficsim"


def _archive_mounts(dataset: NuRecDataset) -> list[str]:
    archives = [Path(path).resolve() for path in dataset.usdz_paths]
    filenames = [path.name for path in archives]
    if len(set(filenames)) != len(filenames):
        raise ValueError("NuRec archive filenames must be unique because duplicate served scene IDs are ambiguous")
    mounts = []
    for path in archives:
        mounts.extend(["-v", f"{path}:/mnt/nre-data/{path.name}:ro"])
    return mounts


def _docker_run(gpu: str | int, name: str, network: str = "host") -> list[str]:
    return ["docker", "run", "-d", "--name", name, "--network", network, "--gpus",
            f"device={gpu}", "-e", "HOME=/tmp"]


def renderer_command(dataset: NuRecDataset, renderer: NuRecRenderer, *, gpu: str | int,
                     name: str, image: str = DEFAULT_NRE_IMAGE, cache_size: int = 2,
                     network: str = "host") -> list[str]:
    """Return Docker argv for one local renderer serving resolved, read-only archives.

    Archive basenames must be unique. Use ``network='none'`` to serve only the container's
    loopback namespace. This function creates no directories, starts no processes and
    connects to no service.
    """
    if not isinstance(dataset, NuRecDataset) or not isinstance(renderer, NuRecRenderer):
        raise ValueError("NRE serve requires NuRecDataset and NuRecRenderer")
    if network not in {"host", "none"}:
        raise ValueError("NRE network must be host or none")
    require_positive_integer(cache_size, "cache_size")
    port = local_port(renderer.endpoint, "NRE")
    command = _docker_run(gpu, name, network) + _archive_mounts(dataset)
    if renderer.asset_directory is not None:
        client_path = Path(renderer.asset_directory).resolve()
        server_path = renderer.server_asset_directory or str(client_path)
        command.extend(["-v", f"{client_path}:{server_path}:ro"])
    command.extend([
        "--entrypoint", "/app/internal/scripts/pycena/runtime/pycena_nrm_full", image,
        "serve-grpc", "--host=0.0.0.0", f"--port={port}",
        "--artifact-glob=/mnt/nre-data/*.usdz", f"--cache-size={cache_size}",
        "--enable-editing-actors",
    ])
    return command


def start_renderer(
    dataset: NuRecDataset, renderer: NuRecRenderer, *, gpu: str | int, name: str,
    network: str = "host", timeout_s: float = 600., log: Callable[[str], Any] = print,
) -> str:
    """Start one local renderer and return its container identity once it serves.

    Creates the renderer's asset directory. The caller stops the container. With
    ``network='none'``, only containers that join its network namespace reach the renderer.
    """
    command = renderer_command(dataset, renderer, gpu=gpu, name=name, network=network)

    def prepare() -> None:
        if renderer.asset_directory is not None:
            Path(renderer.asset_directory).mkdir(parents=True, exist_ok=True)

    return start_container(
        command, name=name, ready_log="Serving on", timeout_s=timeout_s, prepare=prepare,
        log=lambda message: log(f"Starting NRE: endpoint={renderer.endpoint}, GPU={gpu}, container={name}"),
    )


def default_renderer_container_name(renderer: NuRecRenderer) -> str:
    """Return the default renderer container name without reading a dataset."""
    if not isinstance(renderer, NuRecRenderer):
        raise ValueError("NRE requires NuRecRenderer")
    return f"avsectester-nre-{local_port(renderer.endpoint, 'NRE')}"


def traffic_command(dataset: NuRecDataset, traffic: AlpaSimTraffic, *, gpu: str | int,
                    name: str, image: str, models: str | Path) -> list[str]:
    """Return Docker argv for local CATK traffic with read-only scenes and weights.

    The configured endpoint must be local. Every archive is mounted separately
    under /mnt/nre-data, so its basename must be unique. This function has no
    filesystem, process or network side effects.
    """
    if not isinstance(dataset, NuRecDataset) or not isinstance(traffic, AlpaSimTraffic):
        raise ValueError("Traffic serve requires NuRecDataset and AlpaSimTraffic")
    port = local_port(traffic.endpoint, "trafficsim")
    command = _docker_run(gpu, name) + _archive_mounts(dataset)
    command.extend([
        "-v", f"{Path(models).resolve()}:/mnt/trafficsim-models:ro",
        "-e", "OMP_NUM_THREADS=1", "-e", "MKL_NUM_THREADS=1",
        "--entrypoint", "catk_trafficsim_server", image,
        f"server.port={port}", "catk.loader.usdz_folder=/mnt/nre-data",
        "catk.loader.prediction_steps=15", "hydra.run.dir=/tmp/trafficsim-hydra",
    ])
    return command


def default_traffic_container_name(traffic: AlpaSimTraffic) -> str:
    """Return the default traffic container name without reading a dataset."""
    if not isinstance(traffic, AlpaSimTraffic):
        raise ValueError("Traffic commands require AlpaSimTraffic")
    return f"avsectester-trafficsim-{local_port(traffic.endpoint, 'trafficsim')}"


__all__ = ["start_renderer"]
