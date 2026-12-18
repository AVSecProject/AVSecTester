"""Describe host services needed by a loaded experiment or segment selection."""

from __future__ import annotations

from typing import Any

from avsectester.closed_loop.simulators.carla import CarlaSimulator
from avsectester.closed_loop.simulators.carla.autoware import AutowareDrivingSystem
from avsectester.closed_loop.simulators.carla_nurec import CarlaNuRecSimulator
from avsectester.closed_loop.simulators.nurec import AlpaSimTraffic, NuRecRenderer, NuRecSimulator
from avsectester.closed_loop.simulators.nurec.server import (
    default_renderer_container_name, default_traffic_container_name,
)
from avsectester.closed_loop.simulators.recorded import RecordedReplaySimulator

from .config import ExperimentConfiguration, SelectionConfiguration


def _local_container_name(service: Any, name: Any) -> str | None:
    if service is None:
        return None
    try:
        return name(service)
    except ValueError:
        return None


def describe_services(
    configuration: ExperimentConfiguration | SelectionConfiguration,
) -> dict[str, Any]:
    """Return the Compose and local-service needs without starting simulator SDKs or models."""
    simulator = configuration.simulator
    carla = isinstance(simulator, (CarlaSimulator, CarlaNuRecSimulator))
    nurec = isinstance(simulator, (NuRecSimulator, CarlaNuRecSimulator))
    replay = isinstance(simulator, RecordedReplaySimulator)
    if not (carla or nurec or replay):
        raise ValueError(f"Unsupported simulator for avsec services: {type(simulator).__name__}")
    hosted = getattr(simulator, "external_driving_system", None)
    autoware = isinstance(hosted, AutowareDrivingSystem)
    renderer = getattr(simulator, "renderer", None)
    traffic = getattr(simulator, "traffic", None)
    if replay:
        experiment_service = "carla-experiment"
        mode = "exec"
        up_services = ["carla-experiment"]
    elif isinstance(simulator, CarlaSimulator):
        experiment_service = "carla-experiment"
        mode = "exec"
        up_services = ["carla-server", "carla-experiment"]
    else:
        experiment_service = "nurec-experiment"
        mode = "run"
        up_services = ["carla-server"] if carla else []
    return {
        "simulator": type(simulator).__name__,
        "experiment_service": experiment_service,
        "mode": mode,
        "up_services": up_services,
        "no_deps": replay,
        "autoware_overlays": autoware,
        "needs_nre": isinstance(renderer, NuRecRenderer),
        "needs_traffic": isinstance(traffic, AlpaSimTraffic),
        "nre_container_name": _local_container_name(
            renderer if isinstance(renderer, NuRecRenderer) else None, default_renderer_container_name,
        ),
        "traffic_container_name": _local_container_name(
            traffic if isinstance(traffic, AlpaSimTraffic) else None, default_traffic_container_name,
        ),
        "uses_carla_gpu": carla,
        "uses_nurec_gpu": nurec,
    }
