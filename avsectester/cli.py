"""Prepare, execute and evaluate experiments through the public experiment API."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from copy import copy
from dataclasses import dataclass, replace
import json
import logging
from os.path import relpath
from pathlib import Path
import shlex
import shutil
from typing import Annotated, Any, NoReturn, TYPE_CHECKING, TypeVar

import typer
import yaml  # type: ignore[import-untyped]

from avsectester import __version__
from avsectester.logging_config import configure_logging
from avsectester.closed_loop.docker_containers import (
    remove_exited_container, start_container, stop_container,
)
from avsectester.closed_loop.harmonizer_service import DEFAULT_HARMONIZER_CHECKPOINT
from avsectester.closed_loop.local_services import local_services
from avsectester.closed_loop.simulators.implemented.nurec.server import DEFAULT_NRE_IMAGE, DEFAULT_TRAFFIC_IMAGE
from avsectester.experiment import (
    ConfigurationMismatchError, Experiment, ExperimentConfiguration, ExperimentResult,
    PreparedExperiment, SelectionConfiguration, load_configuration, load_selection_configuration,
)
from avsectester.experiment.output_directory import run_directory, stored_repeat
from avsectester.type_paths import configuration_value
from avsectester.validation import require_positive_number

if TYPE_CHECKING:
    from avsectester.closed_loop.simulators.base import Simulator
    from avsectester.closed_loop.simulators.implemented.nurec import AlpaSimTraffic, NuRecRenderer
    from avsectester.datasets import Dataset

logger = logging.getLogger(__name__)
app = typer.Typer(help="Adversarial security testing for AV systems.")
'Command-line application and its service subcommands.'
nre_app = typer.Typer(help="Start and stop the configured local NuRec renderer.")
app.add_typer(nre_app, name="nre")
trafficsim_app = typer.Typer(help="Start and stop configured local CATK traffic.")
app.add_typer(trafficsim_app, name="trafficsim")
scenic_app = typer.Typer(help="Generate frozen CARLA recipes from Scenic programs.")
app.add_typer(scenic_app, name="scenic")
segments_app = typer.Typer(help="Select and save scenario windows.")
app.add_typer(segments_app, name="segments")
_CONFIGURATION_ERRORS = (ValueError, TypeError, ImportError, AttributeError, FileNotFoundError,
                         yaml.YAMLError)
_ExperimentFile = Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True,
                                                help="Experiment YAML file.")]
_NREGPU = Annotated[str | None, typer.Option(help="Host GPU for an automatically started NRE.")]
_NREName = Annotated[str | None, typer.Option(help="Name of an automatically started NRE container.")]
_NREPort = Annotated[int | None, typer.Option(min=1, max=65535, help="Local NRE port instead of the configured endpoint.")]
_TrafficGPU = Annotated[str | None, typer.Option(help="Host GPU for automatically started traffic.")]
_TrafficModels = Annotated[Path | None, typer.Option(file_okay=False, help="Local CATK weights directory.")]
_TrafficName = Annotated[str | None, typer.Option(help="Name of an automatically started traffic container.")]
_HarmonizerGPU = Annotated[str | None, typer.Option(help="Host GPU for an automatically started harmonizer.")]
_HarmonizerPort = Annotated[int | None, typer.Option(
    min=1, max=65535, help="Local harmonizer port instead of the configured endpoint.",
)]
_HarmonizerCheckpoint = Annotated[Path, typer.Option(dir_okay=False, help="Host harmonizer checkpoint path.")]
_ServiceTimeout = Annotated[float, typer.Option(min=.001, help="Service startup timeout in seconds.")]
_DEFAULT_SERVICE_TIMEOUT = 600.
_Configuration = TypeVar("_Configuration", ExperimentConfiguration, SelectionConfiguration)


@dataclass(frozen=True)
class _ServiceOptions:
    """Command-line settings of the local services that a command may start."""

    nre_gpu: str | None
    nre_name: str | None
    nre_port: int | None
    trafficsim_gpu: str | None
    trafficsim_models: Path | None
    trafficsim_name: str | None
    harmonizer_gpu: str | None
    harmonizer_port: int | None
    harmonizer_checkpoint: Path
    timeout: float

    def apply(self, configuration: _Configuration) -> _Configuration:
        """Return the configuration with local endpoint overrides applied."""
        if self.nre_port is None and self.harmonizer_port is None:
            return configuration
        simulator = copy(configuration.simulator)
        if self.nre_port is not None:
            from avsectester.closed_loop.simulators.implemented.nurec import NuRecRenderer

            renderer = getattr(simulator, "renderer", None)
            if not isinstance(renderer, NuRecRenderer):
                raise ValueError("--nre-port requires a simulator with NuRecRenderer")
            setattr(simulator, "renderer", replace(renderer, endpoint=f"127.0.0.1:{self.nre_port}"))
        if self.harmonizer_port is not None:
            from avsectester.rendering.harmonizers import DiffusionHarmonizer

            harmonizer = simulator.harmonizer
            if not isinstance(harmonizer, DiffusionHarmonizer):
                raise ValueError("--harmonizer-port requires a simulator with DiffusionHarmonizer")
            simulator.harmonizer = replace(harmonizer, endpoint=f"127.0.0.1:{self.harmonizer_port}")
        return replace(configuration, simulator=simulator)

    def scope(self, dataset: Dataset, simulator: Simulator) -> AbstractContextManager[None]:
        return local_services(dataset, simulator, nre_gpu=self.nre_gpu, nre_name=self.nre_name,
                              trafficsim_gpu=self.trafficsim_gpu, trafficsim_models=self.trafficsim_models,
                              trafficsim_name=self.trafficsim_name, harmonizer_gpu=self.harmonizer_gpu,
                              harmonizer_checkpoint=self.harmonizer_checkpoint,
                              timeout_s=self.timeout, log=typer.echo)


def _configuration(path: Path) -> ExperimentConfiguration:
    try:
        configuration = load_configuration(path)
        if configuration.runs.output is None:
            raise ValueError("CLI experiments require an output directory in runs.output")
        Experiment.validate_configuration(configuration)
        return configuration
    except _CONFIGURATION_ERRORS as error:
        _configuration_error(error)
    except KeyboardInterrupt:
        typer.echo("Configuration loading interrupted.", err=True)
        raise typer.Exit(130) from None
    except Exception as error:
        typer.echo(f"Configuration load error: {type(error).__name__}: {error}", err=True)
        raise typer.Exit(1) from error


def _configuration_error(error: Exception) -> NoReturn:
    typer.echo(f"Configuration error: {type(error).__name__}: {error}", err=True)
    raise typer.Exit(2) from error


def _evaluate_result(result: ExperimentResult, configuration: ExperimentConfiguration) -> Any:
    from avsectester.experiment import evaluate
    from avsectester.experiment.html_report import write_offline_html

    assert configuration.runs.output is not None
    write_offline_html(configuration.runs.output)
    return evaluate(result, configuration)


def _print_report(report: Any, result: ExperimentResult,
                  configuration: ExperimentConfiguration) -> None:
    for notice in result.notices:
        typer.echo(notice)
    typer.echo(report.format_summary())
    assert configuration.runs.output is not None
    typer.echo(f"Offline HTML: {configuration.runs.output / 'offline_report.html'}")
    typer.echo(f"Evaluation HTML: {configuration.runs.output / 'evaluation_report.html'}")
    for failure in result.failures:
        assert configuration.runs.output is not None
        destination = run_directory(configuration.runs.output, failure.segment_index,
                                    failure.seed, failure.treatment,
                                    stored_repeat(configuration.runs.repeats, failure.repeat))
        typer.echo(f"Failed run: {destination}: {failure.error or failure.log.status}", err=True)


def _exit_code(result: ExperimentResult, report: Any) -> int:
    return 1 if result.failures or report.metric_errors else 0


def _partial_report(configuration: ExperimentConfiguration, saved_this_call: bool) -> None:
    if not saved_this_call:
        return
    assert configuration.runs.output is not None
    try:
        partial = ExperimentResult.load(configuration.runs.output, configuration)
        report = _evaluate_result(partial, configuration)
        _print_report(report, partial, configuration)
    except KeyboardInterrupt:
        typer.echo("Partial evaluation interrupted.", err=True)
    except Exception as error:
        typer.echo(f"Partial evaluation unavailable: {type(error).__name__}: {error}", err=True)


@app.command()
def version() -> None:
    """Print the installed AVSecTester version."""
    typer.echo(f"avsectester {__version__}")


@app.command("services")
def services_command(
    config: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    selection: bool = typer.Option(False, help="Read a segment selection configuration."),
) -> None:
    """Describe the services needed by a configuration as JSON."""
    from avsectester.experiment.service_plan import describe_services

    try:
        configuration = load_selection_configuration(config) if selection else load_configuration(config)
        typer.echo(json.dumps(describe_services(configuration), sort_keys=True))
    except _CONFIGURATION_ERRORS as error:
        _configuration_error(error)


@app.command()
def run(
    config: _ExperimentFile,
    prepared: Path | None = typer.Option(
        None, exists=True, file_okay=False, readable=True,
        help="Reuse prepared segments and artifacts saved in this directory.",
    ),
    resume: bool = typer.Option(False, help="Resume preparation and unfinished runs in runs.output."),
    nre_gpu: _NREGPU = None,
    nre_name: _NREName = None,
    nre_port: _NREPort = None,
    trafficsim_gpu: _TrafficGPU = None,
    trafficsim_models: _TrafficModels = None,
    trafficsim_name: _TrafficName = None,
    harmonizer_gpu: _HarmonizerGPU = None,
    harmonizer_port: _HarmonizerPort = None,
    harmonizer_checkpoint: _HarmonizerCheckpoint = DEFAULT_HARMONIZER_CHECKPOINT,
    service_timeout: _ServiceTimeout = _DEFAULT_SERVICE_TIMEOUT,
) -> None:
    """Prepare attacks, execute treatments and write the configured evaluation report."""
    configure_logging()
    if resume and prepared is not None:
        _configuration_error(ValueError("--resume and --prepared cannot be used together"))
    services = _ServiceOptions(
        nre_gpu, nre_name, nre_port, trafficsim_gpu, trafficsim_models, trafficsim_name,
        harmonizer_gpu, harmonizer_port, harmonizer_checkpoint, service_timeout,
    )
    _prepare_or_run(config, services, resume=resume, prepared=prepared, execute=True)


@app.command()
def prepare(
    config: _ExperimentFile,
    resume: bool = typer.Option(False, help="Resume preparation in runs.output."),
    nre_gpu: _NREGPU = None,
    nre_name: _NREName = None,
    nre_port: _NREPort = None,
    trafficsim_gpu: _TrafficGPU = None,
    trafficsim_models: _TrafficModels = None,
    trafficsim_name: _TrafficName = None,
    harmonizer_gpu: _HarmonizerGPU = None,
    harmonizer_port: _HarmonizerPort = None,
    harmonizer_checkpoint: _HarmonizerCheckpoint = DEFAULT_HARMONIZER_CHECKPOINT,
    service_timeout: _ServiceTimeout = _DEFAULT_SERVICE_TIMEOUT,
) -> None:
    """Save preparation and offline output for a later run."""
    configure_logging()
    services = _ServiceOptions(
        nre_gpu, nre_name, nre_port, trafficsim_gpu, trafficsim_models, trafficsim_name,
        harmonizer_gpu, harmonizer_port, harmonizer_checkpoint, service_timeout,
    )
    _prepare_or_run(config, services, resume=resume, prepared=None, execute=False)


def _prepare_or_run(config: Path, services: _ServiceOptions, *, resume: bool, prepared: Path | None,
                    execute: bool) -> None:
    configuration = _configuration(config)
    try:
        configuration = services.apply(configuration)
    except ValueError as error:
        _configuration_error(error)
    output = configuration.runs.output
    assert output is not None
    if output.exists() and not output.is_dir():
        _configuration_error(ValueError(f"Experiment output must be a directory: {output}"))
    if not resume and output.exists() and any(output.iterdir()):
        _configuration_error(ValueError(f"Experiment output already exists: {output}"))
    preparation = None
    source = prepared
    # Experiment.prepare also refreshes a complete preparation, for example after adding a seed.
    if execute and resume and (output / "prepared.json").is_file():
        source = output
    if source is not None:
        try:
            preparation = PreparedExperiment.load(configuration, source)
        except ConfigurationMismatchError as error:
            _configuration_error(error)
        except KeyboardInterrupt:
            typer.echo("Preparation loading interrupted.", err=True)
            raise typer.Exit(130) from None
        except Exception as error:
            typer.echo(f"Preparation load error: {type(error).__name__}: {error}", err=True)
            raise typer.Exit(1) from error
    if preparation is None:
        try:
            Experiment.validate(configuration, resume=resume)
        except _CONFIGURATION_ERRORS as error:
            _configuration_error(error)
        except KeyboardInterrupt:
            typer.echo("Preparation validation interrupted.", err=True)
            raise typer.Exit(130) from None
        except Exception as error:
            typer.echo(f"Preparation validation error: {type(error).__name__}: {error}", err=True)
            raise typer.Exit(1) from error

    saved_this_call = resume and (output / "prepared.json").is_file()
    phase = "services"
    exit_code = 0
    try:
        with services.scope(configuration.dataset, configuration.simulator):
            phase = "execution" if execute else "preparation"
            if preparation is None:
                preparation = Experiment.prepare(configuration, resume=resume)
                saved_this_call = (output / "prepared.json").is_file()
            else:
                if not resume:
                    preparation.save(output)
                saved_this_call = True
            if execute:
                result = Experiment.execute(preparation, resume=resume)
                phase = "evaluation"
                report = _evaluate_result(result, configuration)
                _print_report(report, result, configuration)
                exit_code = _exit_code(result, report)
    except ConfigurationMismatchError as error:
        _configuration_error(error)
    except KeyboardInterrupt:
        if phase == "services":
            typer.echo("Service startup interrupted.", err=True)
        elif phase == "evaluation":
            typer.echo("Evaluation interrupted. Report files may be incomplete. Saved run logs remain "
                       "available for evaluation.", err=True)
        elif execute:
            typer.echo("Preparation or execution interrupted.", err=True)
            _partial_report(configuration, saved_this_call)
        else:
            typer.echo("Preparation interrupted.", err=True)
        if saved_this_call:
            typer.echo(f"Output directory: {output}")
        raise typer.Exit(130) from None
    except Exception as error:
        if phase == "services" and isinstance(error, _CONFIGURATION_ERRORS):
            _configuration_error(error)
        label = "Service" if phase == "services" else phase.capitalize()
        typer.echo(f"{label} error: {type(error).__name__}: {error}", err=True)
        if phase == "execution":
            _partial_report(configuration, saved_this_call)
        if saved_this_call:
            typer.echo(f"Output directory: {output}")
        raise typer.Exit(1) from error
    if not execute:
        typer.echo(f"Offline HTML: {output / 'offline_report.html'}")
    typer.echo(f"Output directory: {output}")
    raise typer.Exit(exit_code)


@app.command()
def evaluate(
    config: Path = typer.Argument(
        ..., exists=True, dir_okay=False, readable=True, help="Experiment YAML file.",
    ),
) -> None:
    """Recompute evaluation from saved run logs without running a simulator or reading a dataset."""
    configure_logging()
    configuration = _configuration(config)
    assert configuration.runs.output is not None
    if not (configuration.runs.output / "prepared.json").is_file():
        typer.echo(f"No saved experiment results found: {configuration.runs.output / 'prepared.json'}", err=True)
        raise typer.Exit(1)
    logger.info("loading saved run logs from %s ...", configuration.runs.output)
    try:
        result = ExperimentResult.load(configuration.runs.output, configuration)
    except ConfigurationMismatchError as error:
        _configuration_error(error)
    except KeyboardInterrupt:
        typer.echo("Result loading interrupted.", err=True)
        raise typer.Exit(130) from None
    except Exception as error:
        typer.echo(f"Result load error: {type(error).__name__}: {error}", err=True)
        raise typer.Exit(1) from error
    try:
        report = _evaluate_result(result, configuration)
        _print_report(report, result, configuration)
    except KeyboardInterrupt:
        typer.echo("Evaluation interrupted. Report files may be incomplete. Saved run logs remain "
                   "available for evaluation.", err=True)
        typer.echo(f"Output directory: {configuration.runs.output}")
        raise typer.Exit(130) from None
    except Exception as error:
        typer.echo(f"Evaluation error: {type(error).__name__}: {error}", err=True)
        typer.echo(f"Output directory: {configuration.runs.output}")
        raise typer.Exit(1) from error
    typer.echo(f"Output directory: {configuration.runs.output}")
    raise typer.Exit(_exit_code(result, report))


def _nre_configuration(config: Path) -> tuple[ExperimentConfiguration, NuRecRenderer]:
    from avsectester.closed_loop.simulators.implemented.nurec import NuRecRenderer

    try:
        configuration = load_configuration(config)
        renderer = getattr(configuration.simulator, "renderer", None)
        if not isinstance(renderer, NuRecRenderer):
            raise ValueError("NRE commands require NuRecRenderer")
        return configuration, renderer
    except _CONFIGURATION_ERRORS as error:
        _configuration_error(error)


def _nre_launch_spec(config: Path, gpu: str, name: str | None, image: str, cache_size: int,
                     network: str) -> tuple[ExperimentConfiguration, list[str], str]:
    from avsectester.closed_loop.simulators.implemented.nurec.server import (
        default_renderer_container_name, renderer_command,
    )

    configuration, renderer = _nre_configuration(config)
    try:
        chosen_name = name or default_renderer_container_name(renderer)
        command = renderer_command(configuration.dataset, renderer, gpu=gpu,
                                   name=chosen_name, image=image, cache_size=cache_size, network=network)
        return configuration, command, chosen_name
    except _CONFIGURATION_ERRORS as error:
        _configuration_error(error)


def _start_service(command: list[str], *, name: str, service: str, timeout: float,
                   dry_run: bool, ready_log: str, readiness: Callable[[float], Any] | None = None,
                   prepare: Callable[[], Any] | None = None) -> None:
    """Adapt lifecycle exceptions and dry-run output to CLI exit conventions."""
    if dry_run:
        typer.echo(shlex.join(command))
        return
    if shutil.which("docker") is None:
        typer.echo(f"{service} startup error: Docker is not available on PATH. "
                   "Use --dry-run to print the command", err=True)
        raise typer.Exit(1)
    try:
        if remove_exited_container(name):
            typer.echo(f"Removed exited {service} container: {name}")
        start_container(command, name=name, ready_log=ready_log, timeout_s=timeout,
                        readiness=readiness, prepare=prepare, log=typer.echo)
    except KeyboardInterrupt:
        typer.echo(f"{service} startup interrupted.", err=True)
        raise typer.Exit(130) from None
    except Exception as error:
        typer.echo(f"{service} startup error: {error}", err=True)
        raise typer.Exit(1) from error


def _stop_service(name: str, service: str) -> None:
    try:
        stop_container(name)
    except Exception as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    typer.echo(f"Stopped and removed {service} container: {name}")


@nre_app.command("serve")
def nre_serve(
    config: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    gpu: str = typer.Option(..., help="Host GPU index passed to Docker --gpus device=N."),
    name: str | None = typer.Option(None, help="Container name. Default avsectester-nre-PORT."),
    image: str = typer.Option(DEFAULT_NRE_IMAGE),
    cache_size: int = typer.Option(2, min=1),
    network: str = typer.Option("host", help="Docker network, host or none."),
    timeout: float = typer.Option(600., min=0.001),
    dry_run: bool = typer.Option(False, help="Print the command without creating files or containers."),
) -> None:
    """Start the configured local NRE and wait for its Serving on log message."""
    try:
        require_positive_number(timeout, "timeout")
    except _CONFIGURATION_ERRORS as error:
        _configuration_error(error)
    configuration, command, chosen_name = _nre_launch_spec(config, gpu, name, image, cache_size, network)
    renderer = getattr(configuration.simulator, "renderer", None)
    assert renderer is not None  # Checked by _nre_launch_spec.

    def prepare() -> None:
        if renderer.asset_directory is not None:
            Path(renderer.asset_directory).mkdir(parents=True, exist_ok=True)

    _start_service(command, name=chosen_name, service="NRE", timeout=timeout, dry_run=dry_run,
                     ready_log="Serving on", prepare=prepare)
    if not dry_run:
        typer.echo(f"NRE ready: endpoint={renderer.endpoint}, GPU={gpu}, "
                   f"scenes={len(configuration.dataset.usdz_paths)}, container={chosen_name}")
        typer.echo(f"Stop it with: {shlex.join(['nre', 'stop', str(config), '--name', chosen_name])}")


@nre_app.command("stop")
def nre_stop(
    config: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    name: str | None = typer.Option(None),
) -> None:
    """Stop and remove the local renderer container selected by this configuration."""
    from avsectester.closed_loop.simulators.implemented.nurec.server import default_renderer_container_name

    _, renderer = _nre_configuration(config)
    try:
        chosen_name = name or default_renderer_container_name(renderer)
    except _CONFIGURATION_ERRORS as error:
        _configuration_error(error)
    _stop_service(chosen_name, "NRE")


class _ScenicDumper(yaml.SafeDumper):
    """Keep vectors and matrices compact in generated recipes."""

    def represent_sequence(
        self, tag: str, sequence: list[Any], flow_style: bool | None = None,
    ) -> Any:
        scalars = (str, int, float, bool, type(None))
        flow_style = all(isinstance(item, scalars) for item in sequence) or all(
            isinstance(row, list) and all(isinstance(item, scalars) for item in row)
            for row in sequence
        )
        return super().represent_sequence(tag, sequence, flow_style)


@segments_app.command("select")
def select_command(
    config: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True,
                                          help="Segment selection YAML.")],
    output: Path = typer.Option(..., "--output", dir_okay=False, help="New segment JSON file."),
    nre_gpu: _NREGPU = None,
    nre_name: _NREName = None,
    nre_port: _NREPort = None,
    trafficsim_gpu: _TrafficGPU = None,
    trafficsim_models: _TrafficModels = None,
    trafficsim_name: _TrafficName = None,
    harmonizer_gpu: _HarmonizerGPU = None,
    harmonizer_port: _HarmonizerPort = None,
    harmonizer_checkpoint: _HarmonizerCheckpoint = DEFAULT_HARMONIZER_CHECKPOINT,
    service_timeout: _ServiceTimeout = _DEFAULT_SERVICE_TIMEOUT,
) -> None:
    """Select recorded scenario windows and write their partitioned segment file."""
    configure_logging()
    try:
        services = _ServiceOptions(
            nre_gpu, nre_name, nre_port, trafficsim_gpu, trafficsim_models, trafficsim_name,
            harmonizer_gpu, harmonizer_port, harmonizer_checkpoint, service_timeout,
        )
        selection = services.apply(load_selection_configuration(config))
        if output.exists():
            raise FileExistsError(f"Segment file already exists: {output}")
        scope = (services.scope(selection.dataset, selection.simulator)
                 if selection.selector.requires_simulator_services else nullcontext())
        with scope:
            document = selection.select(output)
    except (*_CONFIGURATION_ERRORS, FileExistsError) as error:
        _configuration_error(error)
    except KeyboardInterrupt:
        typer.echo("Segment selection interrupted.", err=True)
        raise typer.Exit(130) from None
    except Exception as error:
        typer.echo(
            f"Segment selection error: {type(error).__name__}: {error}", err=True,
        )
        raise typer.Exit(1) from error
    for part, counts in document.parts.items():
        typer.echo(f"{part}: {counts['scenarios']} scenarios, {counts['segments']} segments")
    if not document.parts:
        typer.echo("No segments selected.")
    typer.echo(f"Segment file: {document.path}")


@scenic_app.command("generate")
def scenic_generate(
    programs: list[Path] = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    template: Path = typer.Option(..., exists=True, dir_okay=False, readable=True),
    map_directory: Path = typer.Option(..., exists=True, file_okay=False, readable=True),
    count: int = typer.Option(..., min=1, help="Number of recipes per program."),
    seed: int = typer.Option(..., min=0, help="Seed applied separately to each program."),
    output: Path = typer.Option(..., dir_okay=False),
) -> None:
    """Sample Scenic programs and write a reusable CarlaDataset component."""
    from avsectester.datasets.implemented.carla.scenic_scenarios import generate_carla_recipes

    try:
        if output.exists():
            raise FileExistsError(f"Scenic output already exists: {output}")
        recipes = generate_carla_recipes(programs, template, map_directory, count, seed)
        specification = {"type": "CarlaDataset", "options": {
            "map_directory": relpath(map_directory.resolve(), output.resolve().parent),
            "recipes": configuration_value(recipes),
        }}
        command = shlex.join(["avsectester", "scenic", "generate", *map(str, programs),
                              "--template", str(template), "--map-directory", str(map_directory),
                              "--count", str(count), "--seed", str(seed), "--output", str(output)])
        body = yaml.dump(specification, Dumper=_ScenicDumper, sort_keys=False)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(f"# Generated by {command}\n{body}")
    except (*_CONFIGURATION_ERRORS, OSError, RuntimeError, SyntaxError) as error:
        _configuration_error(error)
    typer.echo(f"Wrote {len(recipes)} CARLA recipes to {output}")


def _traffic_configuration(config: Path) -> tuple[ExperimentConfiguration, AlpaSimTraffic]:
    from avsectester.closed_loop.simulators.implemented.nurec import AlpaSimTraffic

    try:
        configuration = load_configuration(config)
        traffic = getattr(configuration.simulator, "traffic", None)
        if not isinstance(traffic, AlpaSimTraffic):
            raise ValueError("Trafficsim commands require simulator.options.traffic: AlpaSimTraffic")
        return configuration, traffic
    except _CONFIGURATION_ERRORS as error:
        _configuration_error(error)


@trafficsim_app.command("serve")
def trafficsim_serve(
    config: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    gpu: str = typer.Option(..., help="Host GPU index passed to Docker --gpus device=N."),
    models: Path = typer.Option(..., file_okay=False, help="Directory containing CATK weights and tokens."),
    name: str | None = typer.Option(None, help="Container name. Default avsectester-trafficsim-PORT."),
    image: str = typer.Option(DEFAULT_TRAFFIC_IMAGE),
    timeout: float = typer.Option(600., min=0.001),
    dry_run: bool = typer.Option(False, help="Print the command without creating files or containers."),
) -> None:
    """Start CATK traffic and wait for its startup log and successful metadata RPC."""
    from avsectester.closed_loop.simulators.implemented.nurec.server import (
        default_traffic_container_name, traffic_command,
    )

    configuration, traffic = _traffic_configuration(config)
    try:
        require_positive_number(timeout, "timeout")
        chosen_name = name or default_traffic_container_name(traffic)
        command = traffic_command(configuration.dataset, traffic, gpu=gpu, name=chosen_name,
                                  image=image, models=models)
        if not dry_run and not models.is_dir():
            raise ValueError(f"Traffic model directory does not exist: {models}")
    except _CONFIGURATION_ERRORS as error:
        _configuration_error(error)

    def ready(remaining: float) -> Any:
        return traffic.get_metadata(timeout_s=min(1., remaining))

    _start_service(command, name=chosen_name, service="trafficsim", timeout=timeout, dry_run=dry_run,
                     ready_log="Starting CATK traffic gRPC server on", readiness=ready)
    if not dry_run:
        typer.echo(f"Trafficsim ready: endpoint={traffic.endpoint}, GPU={gpu}, "
                   f"scenes={len(configuration.dataset.usdz_paths)}, container={chosen_name}")
        typer.echo(f"Stop it with: {shlex.join(['trafficsim', 'stop', str(config), '--name', chosen_name])}")


@trafficsim_app.command("stop")
def trafficsim_stop(
    config: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    name: str | None = typer.Option(None),
) -> None:
    """Stop the configured traffic container without scanning the dataset or model paths."""
    from avsectester.closed_loop.simulators.implemented.nurec.server import default_traffic_container_name

    _, traffic = _traffic_configuration(config)
    try:
        chosen_name = name or default_traffic_container_name(traffic)
    except _CONFIGURATION_ERRORS as error:
        _configuration_error(error)
    _stop_service(chosen_name, "trafficsim")


if __name__ == "__main__":
    app()


__all__ = [
    'app',
]
