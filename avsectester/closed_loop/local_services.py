"""Manage the local services needed by a run or segment selection."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import os
from pathlib import Path
import re
from typing import Any

from avsectester.closed_loop.docker_containers import (
    remove_exited_container, start_container, stop_container,
)
from avsectester.closed_loop.harmonizer_service import (
    default_harmonizer_container_name, start_harmonizer,
)
from avsectester.closed_loop.simulators.base import Simulator
from avsectester.closed_loop.simulators.implemented.nurec.renderer import NuRecRenderer
from avsectester.closed_loop.simulators.implemented.nurec.server import (
    DEFAULT_TRAFFIC_IMAGE, default_renderer_container_name, default_traffic_container_name,
    start_renderer, traffic_command,
)
from avsectester.closed_loop.simulators.implemented.nurec.traffic import AlpaSimTraffic
from avsectester.datasets.base import Dataset
from avsectester.datasets.implemented.nurec import NuRecDataset
from avsectester.rendering.harmonizers import DiffusionHarmonizer
from avsectester.validation import require_positive_number


# Host GPU index of the experiment container, set by the nurec-experiment Compose service.
# NVIDIA_VISIBLE_DEVICES cannot carry it: CDI runtimes replace it with "void" in the container.
HOST_GPU_VARIABLE = "AVSECTESTER_HOST_GPU"
"""Environment variable that supplies a host GPU index for automatic service startup."""


def _service_gpu(value: str | int | None) -> str:
    chosen = os.environ.get(HOST_GPU_VARIABLE) if value is None else str(value)
    if chosen is None or re.fullmatch(r"[0-9]+", chosen) is None:
        raise ValueError(f"Specify a service GPU explicitly, or set {HOST_GPU_VARIABLE} "
                         "to a single nonnegative integer host GPU index")
    return chosen


def _check_scenes(service: str, endpoint: str, served: tuple[str, ...], expected: set[str]) -> None:
    missing = expected - set(served)
    if missing:
        raise ValueError(f"The {service} at {endpoint} serves other scenes and is missing dataset scenes: "
                         + ", ".join(sorted(missing)))


@contextmanager
def local_services(
    dataset: Dataset, simulator: Simulator, *, nre_gpu: str | int | None = None,
    nre_name: str | None = None, trafficsim_gpu: str | int | None = None,
    trafficsim_models: str | Path | None = None, trafficsim_name: str | None = None,
    harmonizer_gpu: str | int | None = None, harmonizer_checkpoint: str | Path | None = None,
    timeout_s: float = 600., log: Callable[[str], Any] = print,
) -> Iterator[None]:
    """Reuse compatible NRE, traffic and harmonizer services or start local containers.

    Only services started here are stopped, in reverse order, on normal exit or failure.
    Cleanup errors become notes on the original exception. After success they are logged
    without replacing the experiment's result.
    """
    require_positive_number(timeout_s, "timeout_s")
    renderer = getattr(simulator, "renderer", None)
    traffic = getattr(simulator, "traffic", None)
    harmonizer = simulator.harmonizer
    owned: list[tuple[str, str, str]] = []
    original: BaseException | None = None
    try:
        if isinstance(renderer, NuRecRenderer) or traffic is not None:
            if not isinstance(dataset, NuRecDataset):
                raise ValueError("Automatic NuRec services require NuRecDataset")
            expected = {scenario.id for scenario in dataset.scenarios()}
            if isinstance(renderer, NuRecRenderer):
                served = renderer.served_scenes()
                if served is not None:
                    _check_scenes("NRE", renderer.endpoint, served, expected)
                    log(f"Reusing NRE: endpoint={renderer.endpoint}")
                else:
                    name = nre_name or default_renderer_container_name(renderer)
                    gpu = _service_gpu(nre_gpu)
                    if remove_exited_container(name):
                        log(f"Removed exited NRE container: {name}")
                    identity = start_renderer(dataset, renderer, gpu=gpu, name=name, timeout_s=timeout_s, log=log)
                    owned.append(("NRE", name, identity))
            if traffic is not None:
                if not isinstance(traffic, AlpaSimTraffic):
                    raise ValueError("Automatic traffic services require AlpaSimTraffic")
                served = traffic.served_scenes()
                if served is not None:
                    _check_scenes("trafficsim", traffic.endpoint, served, expected)
                    log(f"Reusing trafficsim: endpoint={traffic.endpoint}")
                else:
                    if trafficsim_models is None:
                        raise ValueError("Starting trafficsim requires --trafficsim-models")
                    models = Path(trafficsim_models)
                    if not models.is_dir():
                        raise ValueError(f"Traffic model directory does not exist: {models}")
                    name = trafficsim_name or default_traffic_container_name(traffic)
                    gpu = _service_gpu(trafficsim_gpu)
                    command = traffic_command(dataset, traffic, gpu=gpu, name=name,
                                              image=DEFAULT_TRAFFIC_IMAGE, models=models)
                    if remove_exited_container(name):
                        log(f"Removed exited trafficsim container: {name}")
                    identity = start_container(command, name=name, ready_log="Starting CATK traffic gRPC server on",
                                    timeout_s=timeout_s,
                                    readiness=lambda remaining: traffic.get_metadata(timeout_s=min(1., remaining)),
                                    log=lambda message: log(f"Starting trafficsim: endpoint={traffic.endpoint}, GPU={gpu}, container={name}"))
                    owned.append(("trafficsim", name, identity))
        if isinstance(harmonizer, DiffusionHarmonizer):
            served_checkpoint = harmonizer.served_checkpoint()
            if served_checkpoint is not None:
                if served_checkpoint != harmonizer.checkpoint_sha256:
                    raise ValueError(
                        f"The harmonizer at {harmonizer.endpoint} serves checkpoint {served_checkpoint}, "
                        f"but the configuration requires {harmonizer.checkpoint_sha256}")
                log(f"Reusing harmonizer: endpoint={harmonizer.endpoint}")
            else:
                if harmonizer_checkpoint is None:
                    raise ValueError("Starting harmonizer requires --harmonizer-checkpoint")
                name = default_harmonizer_container_name(harmonizer)
                gpu = _service_gpu(harmonizer_gpu)
                if remove_exited_container(name):
                    log(f"Removed exited harmonizer container: {name}")
                identity = start_harmonizer(
                    harmonizer, checkpoint=harmonizer_checkpoint, gpu=gpu, name=name,
                    timeout_s=timeout_s, log=log,
                )
                owned.append(("harmonizer", name, identity))
        yield
    except BaseException as error:
        original = error
        raise
    finally:
        for service, name, identity in reversed(owned):
            try:
                stop_container(identity)
            except BaseException as cleanup_error:
                message = f"Unable to stop {service} container {name}: {cleanup_error}"
                if original is not None:
                    original.add_note(message)
                log(message)
            else:
                log(f"Stopped and removed {service} container: {name}")


__all__ = ["HOST_GPU_VARIABLE", "local_services"]
