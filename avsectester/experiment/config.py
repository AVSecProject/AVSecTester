"""Construct experiment objects from Python mappings or YAML files.

An experiment declares ``dataset``, ``simulator``, ``avstack``, ``segments``, named
``attacks`` and ``runs`` settings. Attack and driving specifications can be inline mappings or YAML paths.
Every constructed object is selected by one key, ``type``, with keyword arguments in
``options``: a value without a colon names a built-in class (``type: NuRecSimulator``), and
``package.module:name`` names user code (``type: my_project.driving:MyAVStack``). Known
filesystem arguments annotated with Path or os.PathLike are resolved relative to the file
containing them. Other constructor arguments remain user-owned.

``avstack.type`` names an AVStack class or a callable returning an AVStack. It is called with
``options`` for every run and service operation, so each run has a fresh driving history.
Optional ``avstack.bindings`` exposes driving-system components and scorers to closed-loop services.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import partial
from hashlib import sha256
from importlib import import_module
import inspect
from os import PathLike
from pathlib import Path
from types import MappingProxyType, SimpleNamespace, UnionType
from typing import Annotated, Any, TypeAlias, Union, get_args, get_origin, get_type_hints
import warnings

import yaml  # type: ignore[import-untyped]

from avsectester.validation import require_nonnegative_integer, require_positive_integer
from avsectester.attacks import Attack
from avsectester.closed_loop.avstacks.base import AVStack
from avsectester.closed_loop.hooks import Hook, HookSet
from avsectester.closed_loop.avstacks.implemented.modular import NativeHook
from avsectester.execution.runner import RecordingPolicy
from avsectester.closed_loop.avstacks.driving_adapter import DrivingAdapter
from avsectester.closed_loop.simulators.base import Simulator
from avsectester.closed_loop.avstacks.base import ObservationPipeline
from avsectester.closed_loop.timing import (
    HistoryRequirement, SensorTiming, TimingConfiguration, seconds_to_microseconds, validate_decision_period,
)
from avsectester.datasets import Dataset
from avsectester.evaluations.report import EvaluationConfiguration
from avsectester.evaluations.metric import Metric
from avsectester.segments import Part, ScenarioSegment, SegmentFile, load_segments, validate_segments
from avsectester.selections import SegmentSelector, select_segments
from . import configuration_summary, type_registry
from .output_directory import is_repeat_directory_name


HookConfiguration: TypeAlias = HookSet | Callable[[int], HookSet] | None
"""A hook set, a seed-to-hook-set factory, or no hooks."""


@dataclass(frozen=True)
class TreatmentConfiguration:
    """One attack, or an unattacked run, with explicit environment overrides."""

    name: str
    attack_name: str | None = None
    environment: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _name(self.name, "Treatment name")
        if is_repeat_directory_name(self.name):
            raise ValueError(f"Treatment name {self.name!r} is reserved for repeat directories")
        if self.attack_name is not None:
            _name(self.attack_name, "Treatment attack")
        object.__setattr__(self, "environment", _environment_override(self.environment))


class _ConfiguredAttacks(dict[str, Attack]):
    """An attack mapping carrying loader declarations through configuration copies."""

    def __init__(self, attacks: Mapping[str, Attack],
                 specifications: Mapping[str, tuple[Attack, Mapping[str, Any]]]) -> None:
        super().__init__(attacks)
        self.specifications = {name: (attack, deepcopy(parameters))
                               for name, (attack, parameters) in specifications.items()}


@dataclass(frozen=True)
class RunsConfiguration:
    """What to run on the configured components, and how to record and handle those runs."""

    treatments: tuple[TreatmentConfiguration, ...] = ()
    seeds: tuple[int, ...] = (0,)
    decision_steps: int | None = None
    environment: Mapping[str, Any] = field(default_factory=dict)
    recording: RecordingPolicy = field(default_factory=RecordingPolicy)
    output: Path | None = None
    strict: bool = False
    timing: TimingConfiguration = field(default_factory=TimingConfiguration)
    repeats: int = 1
    parts: tuple[Part, ...] | None = None

    def __post_init__(self) -> None:
        from avsectester.closed_loop.environment import normalize_environment

        treatments = tuple(self.treatments)
        if any(not isinstance(item, TreatmentConfiguration) for item in treatments):
            raise TypeError("treatments must contain TreatmentConfiguration values")
        if len({item.name for item in treatments}) != len(treatments):
            raise ValueError("Treatment names must be unique")
        if not self.seeds or any(isinstance(seed, bool) or not isinstance(seed, int)
                                 or seed < 0 for seed in self.seeds):
            raise ValueError("seeds must be a nonempty sequence of nonnegative integers")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must not contain duplicates")
        if self.decision_steps is not None:
            require_positive_integer(self.decision_steps, "decision_steps")
        require_positive_integer(self.repeats, "runs.repeats")
        if self.parts is not None:
            parts = _sequence(self.parts, "runs.parts")
            valid_parts = get_args(Part)
            if not parts or any(part not in valid_parts for part in parts):
                raise ValueError(f"runs.parts must be a nonempty sequence of {', '.join(valid_parts)}")
            if len(set(parts)) != len(parts):
                raise ValueError("runs.parts must not contain duplicates")
            object.__setattr__(self, "parts", parts)
        if not isinstance(self.recording, RecordingPolicy):
            raise TypeError("recording must be RecordingPolicy")
        if not isinstance(self.timing, TimingConfiguration):
            raise TypeError("timing must be TimingConfiguration")
        if not isinstance(self.strict, bool):
            raise TypeError("strict must be boolean")
        object.__setattr__(self, "treatments", treatments)
        object.__setattr__(self, "seeds", tuple(self.seeds))
        object.__setattr__(self, "environment", normalize_environment(self.environment))
        if self.output is not None:
            object.__setattr__(self, "output", Path(self.output))


@dataclass(frozen=True)
class SelectionConfiguration:
    """A dataset, simulator, selector and partition settings with their source descriptions."""

    dataset: Dataset
    simulator: Simulator
    selector: SegmentSelector
    dataset_configuration: Mapping[str, Any]
    selection_configuration: Mapping[str, Any]
    split: Mapping[str, Any] | None = None
    seed: int = 0
    history: HistoryRequirement = field(default_factory=HistoryRequirement)
    deployment_ticks: int = 0
    timing: TimingConfiguration = field(default_factory=TimingConfiguration)
    environment: Mapping[str, Any] = field(default_factory=dict)

    def select(self, output: str | Path) -> SegmentFile:
        """Run selection and save a segment file while the caller manages any services."""
        return select_segments(
            self.dataset, self.simulator, self.selector, output,
            dataset_configuration=self.dataset_configuration,
            selection_configuration=self.selection_configuration,
            split=self.split, seed=self.seed, history=self.history,
            deployment_ticks=self.deployment_ticks, timing=self.timing, environment=self.environment,
        )


@dataclass(frozen=True)
class ExperimentConfiguration:
    """Reusable components and run settings. Every run owns fresh driving and simulator state.

    ``artifacts`` maps configured attack names to directories containing saved offline output.
    """

    dataset: Dataset
    simulator: Simulator
    avstack: DrivingAdapter
    attacks: Mapping[str, Attack] = field(default_factory=dict)
    hooks: HookConfiguration = None
    evaluation: EvaluationConfiguration = field(default_factory=EvaluationConfiguration)
    runs: RunsConfiguration = field(default_factory=RunsConfiguration)
    segments: Sequence[ScenarioSegment] | SegmentFile = field(kw_only=True)
    artifacts: Mapping[str, Path] = field(default_factory=dict, kw_only=True)
    # Loader-owned constructor descriptions. Keeping the source object alongside its options
    # prevents dataclasses.replace(attacks=...) from reusing another attack's description.
    _attack_specifications: Mapping[str, tuple[Attack, Mapping[str, Any]]] = field(
        default_factory=dict, init=False, repr=False, compare=False,
    )

    def __post_init__(self) -> None:
        for name, expected in (("dataset", Dataset), ("simulator", Simulator),
                               ("avstack", DrivingAdapter), ("runs", RunsConfiguration),
                               ("evaluation", EvaluationConfiguration)):
            if not isinstance(getattr(self, name), expected):
                raise TypeError(f"{name} must be {expected.__name__}")
        if self.runs.repeats > 1 and not self.simulator.can_repeat_runs:
            raise ValueError(f"{type(self.simulator).__name__} does not support repeated runs "
                             "(can_repeat_runs is False). Set runs.repeats to 1")
        dataset_step = getattr(self.dataset, "time_step", None)
        if (dataset_step is not None and self.runs.timing.decision_period_us is not None
                and self.runs.timing.decision_period_us != seconds_to_microseconds(dataset_step)):
            raise ValueError("runs.timing.decision_period_us must equal the dataset time grid. "
                             "Segment decision counts remain the difference between frame positions")
        if dataset_step is not None:
            validate_decision_period(self.runs.timing, seconds_to_microseconds(dataset_step))
        self.simulator.validate_timing(self.runs.timing)
        self.runs.recording.validate_topics(self.simulator.message_stages)
        if dataset_step is not None and dataset_step != self.simulator.decision_time_step:
            raise ValueError("dataset.time_step does not match simulator.decision_time_step")
        if not isinstance(self.segments, SegmentFile):
            object.__setattr__(self, "segments", validate_segments(_sequence(self.segments, "segments")))
        _ = self.executed_parts
        specifications = self.attacks.specifications if isinstance(self.attacks, _ConfiguredAttacks) else {}
        attacks = dict(self.attacks)
        for name, attack in attacks.items():
            _name(name, "Attack name")
            if not isinstance(attack, Attack):
                raise TypeError("An attack configuration must construct Attack")
        artifacts = _artifact_paths(self.artifacts, Path.cwd())
        if unknown := artifacts.keys() - attacks.keys():
            raise ValueError(f"artifacts references unknown attacks: {', '.join(sorted(unknown))}")
        object.__setattr__(self, "artifacts", artifacts)
        treatments = self.runs.treatments
        if not treatments:
            treatments = (TreatmentConfiguration("clean"),) + tuple(
                TreatmentConfiguration(name, name) for name in attacks
            )
            object.__setattr__(self, "runs", replace(self.runs, treatments=treatments))
        for item in treatments:
            if item.attack_name is not None and item.attack_name not in attacks:
                raise ValueError(f"Treatment {item.name!r} references unknown attack {item.attack_name!r}")
        if self.hooks is not None and not isinstance(self.hooks, HookSet) and not callable(self.hooks):
            raise TypeError("hooks must be HookSet or a seed-to-HookSet factory")
        configured_attacks = _ConfiguredAttacks(attacks, specifications)
        object.__setattr__(self, "attacks", configured_attacks)
        object.__setattr__(self, "_attack_specifications", configured_attacks.specifications)

    @property
    def scenario_segments(self) -> tuple[ScenarioSegment, ...]:
        """The shared segments in their original order."""
        if isinstance(self.segments, SegmentFile):
            return self.segments.segments
        return tuple(self.segments)

    @property
    def executed_parts(self) -> tuple[Part, ...] | None:
        """The requested parts, or None when the segments are unpartitioned."""
        present = {segment.part for segment in self.scenario_segments if segment.part is not None}
        if not present:
            if self.runs.parts is not None:
                raise ValueError("runs.parts requires partitioned segments")
            return None
        parts: tuple[Part, ...] = self.runs.parts if self.runs.parts is not None else ("test",)
        missing = set(parts) - present
        if missing:
            raise ValueError(f"runs.parts requests parts absent from the segments: {sorted(missing)}")
        return parts

    def execution_segments(self) -> tuple[tuple[int, ScenarioSegment], ...]:
        """Return selected run units with their indices in the full segment collection."""
        parts = self.executed_parts
        return tuple((index, segment) for index, segment in enumerate(self.scenario_segments)
                     if parts is None or segment.part in parts)

    @property
    def configuration_summary(self) -> dict[str, Any]:
        """Describe compatibility on demand, when saving or loading prepared results.

        Loading a configuration does not enumerate the dataset or ask attacks to describe
        their parameters. Python attacks describe their configured inputs on demand.
        """
        return self.describe_configuration()

    def describe_configuration(self) -> dict[str, Any]:
        """Describe preparation inputs without enumerating the dataset."""
        descriptions = {}
        for name, attack in self.attacks.items():
            supplied = self._attack_specifications.get(name)
            try:
                parameters = supplied[1] if supplied is not None and supplied[0] is attack else (
                    attack.configuration_parameters()
                )
                if not isinstance(parameters, Mapping):
                    raise TypeError("Attack.configuration_parameters() must return a mapping")
                parameters = configuration_summary.summary_value(parameters)
            except (TypeError, ValueError) as error:
                warnings.warn(
                    f"Attack {name!r} parameters cannot be described: {error}. "
                    "Saving only its type and environment. Parameter compatibility is unverified. "
                    "Override configuration_parameters() to enable validated loading.",
                    RuntimeWarning, stacklevel=2,
                )
                parameters = None
            description = {"type": configuration_summary.type_name(attack), "parameters": parameters,
                           "environment": configuration_summary.summary_value(attack.environment)}
            if parameters is None:
                description["parameters_verified"] = False
            descriptions[name] = description
        summary: dict[str, Any] = {
            "dataset": {"type": configuration_summary.type_name(self.dataset),
                        "scenarios": list(dict.fromkeys(segment.scenario_id
                                                       for segment in self.scenario_segments))},
            "simulator": configuration_summary.summary_value(self.simulator.identity),
            "attacks": descriptions,
        }
        return summary


def load_configuration(
    config: ExperimentConfiguration | Mapping[str, Any] | str | Path,
) -> ExperimentConfiguration:
    """Load one experiment. File references are relative to their containing YAML file.

    Python mappings may supply Dataset, Simulator, DrivingAdapter, Attack and HookSet
    objects directly. User types are imported Python code and must be trusted.
    """
    if isinstance(config, ExperimentConfiguration):
        _require_attacks(config.attacks)
        _validate_metric_configuration(config)
        return config
    spec, directory = _mapping(config, Path.cwd(), "Experiment")
    _keys(spec, {
        "dataset", "simulator", "avstack", "attacks", "hooks", "evaluation", "runs", "segments", "device",
        "artifacts",
    }, "experiment")
    device = spec.get("device")
    if "device" in spec:
        if not isinstance(device, str):
            raise TypeError("device must be a nonempty string")
        if not device.strip():
            raise ValueError("device must be a nonempty string")
    for key in ("dataset", "simulator", "avstack", "segments"):
        if key not in spec:
            raise ValueError(f"Experiment requires {key!r}")
    attack_specs = spec.get("attacks", {})
    if not isinstance(attack_specs, Mapping):
        raise TypeError("attacks must map names to Attack objects or constructor specifications")
    _require_attacks(attack_specs)
    constructed_attacks = {name: _attack(value, directory, device) for name, value in attack_specs.items()}
    attacks = {name: pair[0] for name, pair in constructed_attacks.items()}
    attack_specifications = {
        name: (attack, parameters) for name, (attack, parameters) in constructed_attacks.items()
        if parameters is not None
    }
    runs = _runs(spec.get("runs", {}), directory, device)
    dataset = _construct(spec["dataset"], directory, Dataset, device)
    configuration = ExperimentConfiguration(
        dataset=dataset,
        simulator=_construct(spec["simulator"], directory, Simulator, device,
                             time_step=getattr(dataset, "time_step", None)),
        avstack=_avstack(spec["avstack"], directory, device),
        attacks=_ConfiguredAttacks(attacks, attack_specifications),
        hooks=_hooks(spec.get("hooks"), directory, device),
        evaluation=_evaluation(spec.get("evaluation"), directory, device),
        runs=runs, segments=_segment_input(spec["segments"], directory),
        artifacts=_artifact_paths(spec.get("artifacts", {}), directory),
    )
    _validate_metric_configuration(configuration)
    return configuration


def _artifact_paths(value: Any, directory: Path) -> dict[str, Path]:
    if not isinstance(value, Mapping):
        raise TypeError("artifacts must map attack names to artifact directories")
    result = {}
    for name, path in value.items():
        name = _name(name, "Artifact attack name")
        if not isinstance(path, (str, PathLike)) or not str(path).strip():
            raise TypeError(f"artifacts.{name} must be a directory path")
        result[name] = _path(path, directory)
    return result


def load_selection_configuration(config: Mapping[str, Any] | str | Path) -> SelectionConfiguration:
    """Load selection settings and YAML-relative component paths without opening the dataset."""
    from avsectester.closed_loop.environment import validate_environment

    specification, directory = _mapping(config, Path.cwd(), "Segment selection")
    required = {"dataset", "simulator", "selector"}
    _keys(specification, required | {"split", "seed", "history", "deployment_ticks", "timing", "environment"},
          "segment selection")
    if missing := required - specification.keys():
        raise ValueError(f"Selection configuration is missing {sorted(missing)}")
    dataset_spec = specification["dataset"]
    dataset = _construct(dataset_spec, directory, Dataset)
    simulator = _construct(specification["simulator"], directory, Simulator,
                           time_step=getattr(dataset, "time_step", None))
    selector = _construct(specification["selector"], directory, SegmentSelector)
    if isinstance(dataset_spec, (str, PathLike)):
        component = str(dataset_spec)
        dataset_description = {"component": component, "sha256": sha256(_path(component, directory).read_bytes()).hexdigest()}
        specification["dataset"] = component
    else:
        dataset_description, _ = _mapping(dataset_spec, directory, "Dataset")
    for key in ("simulator", "selector"):
        if isinstance(specification[key], PathLike):
            specification[key] = str(specification[key])
    split = specification.get("split")
    if split is not None and not isinstance(split, Mapping):
        raise TypeError("split must be a mapping")
    seed = specification.get("seed", 0)
    require_nonnegative_integer(seed, "selection seed")
    deployment_ticks = specification.get("deployment_ticks", 0)
    require_nonnegative_integer(deployment_ticks, "selection deployment_ticks")
    history = specification.get("history", {})
    if not isinstance(history, Mapping):
        raise TypeError("history must be a mapping")
    timing = _timing(specification.get("timing", {}))
    simulator.validate_timing(timing)
    environment = _configured_environment(specification.get("environment"), directory)
    validate_environment(environment, simulator)
    return SelectionConfiguration(
        dataset, simulator, selector, dataset_description, specification,
        split=split, seed=seed, history=HistoryRequirement(**history),
        deployment_ticks=deployment_ticks, timing=timing, environment=environment,
    )


def _segment_input(value: Any, directory: Path) -> tuple[ScenarioSegment, ...] | SegmentFile:
    if isinstance(value, SegmentFile):
        return value
    if isinstance(value, (str, PathLike)):
        return load_segments(_path(value, directory))
    return _sequence(value, "segments")


def _runs(value: Any, directory: Path, device: str | None = None) -> RunsConfiguration:
    if isinstance(value, RunsConfiguration):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("runs must be a mapping or RunsConfiguration")
    _keys(value, {"treatments", "seeds", "decision_steps", "environment", "recording", "output",
                  "strict", "timing", "repeats", "parts"}, "runs")
    recording = value.get("recording", RecordingPolicy())
    if isinstance(recording, Mapping):
        if "every_n_steps" in recording:
            raise ValueError("runs.recording.every_n_steps was replaced by every_n_captures. "
                             "Recording intervals now count each sensor's acquisitions")
        _keys(recording, {"sensor_ids", "representations", "every_n_captures", "topics"}, "runs.recording")
        recording = RecordingPolicy(
            sensor_ids=_sequence(recording.get("sensor_ids", ()), "runs.recording.sensor_ids"),
            representations=_sequence(recording.get("representations", ("model_input",)),
                                      "runs.recording.representations"),
            every_n_captures=recording.get("every_n_captures", 1),
            topics=_sequence(recording.get("topics", ()), "runs.recording.topics"),
        )
    output = value.get("output")
    if output is not None:
        output = _path(output, directory)
    return RunsConfiguration(
        treatments=_treatments(value.get("treatments"), directory, device),
        seeds=_sequence(value.get("seeds", (0,)), "runs.seeds"),
        decision_steps=value.get("decision_steps"),
        environment=_configured_environment(value.get("environment", {}), directory, device),
        recording=recording, output=output, strict=value.get("strict", False),
        timing=_timing(value.get("timing", {})),
        repeats=value.get("repeats", 1),
        parts=_sequence(value["parts"], "runs.parts") if "parts" in value else None,
    )


def _timing(value: Any) -> TimingConfiguration:
    if isinstance(value, TimingConfiguration):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("runs.timing must be a mapping or TimingConfiguration")
    _keys(value, {"decision_period_us", "sensors", "pose_reporting_interval_us", "planner_delay_us",
                  "force_gt_duration_us", "skip_driver_during_force_gt"}, "runs.timing")
    sensors = value.get("sensors", {})
    if not isinstance(sensors, Mapping):
        raise TypeError("runs.timing.sensors must map sensor IDs to timing settings")
    parsed = {}
    for name, specification in sensors.items():
        if isinstance(specification, SensorTiming):
            parsed[name] = specification
            continue
        if not isinstance(specification, Mapping):
            raise TypeError(f"Timing for sensor {name!r} must be a mapping")
        _keys(specification, {"frame_interval_us", "shutter_duration_us"},
              f"runs.timing.sensors.{name}")
        parsed[name] = SensorTiming(**specification)
    return TimingConfiguration(
        decision_period_us=value.get("decision_period_us"), sensors=parsed,
        pose_reporting_interval_us=value.get("pose_reporting_interval_us", 0),
        planner_delay_us=value.get("planner_delay_us", 0),
        force_gt_duration_us=value.get("force_gt_duration_us", 0),
        skip_driver_during_force_gt=value.get("skip_driver_during_force_gt", False),
    )


def _require_attacks(attacks: Mapping[str, Any]) -> None:
    if not attacks:
        raise ValueError("An experiment requires at least one attack")


def _validate_metric_configuration(configuration: ExperimentConfiguration) -> None:
    from avsectester.evaluations.implemented.builtin import DetectionMetrics

    metrics = configuration.evaluation.metrics
    if metrics is None:
        return
    constructor = getattr(configuration.avstack.factory, "avstack_type", None)
    if (isinstance(constructor, type) and issubclass(constructor, AVStack)
            and constructor.provides_detections is False
            and any(isinstance(metric, DetectionMetrics) for metric in metrics)):
        raise ValueError(f"DetectionMetrics requires detections, but {constructor.__name__} "
                         "does not provide detection output")


def _evaluation(value: Any, directory: Path, device: str | None = None) -> EvaluationConfiguration:
    if value is None:
        return EvaluationConfiguration()
    if isinstance(value, EvaluationConfiguration):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("evaluation must be a mapping")
    _keys(value, {"metrics"}, "evaluation")
    metrics = value.get("metrics")
    return EvaluationConfiguration(
        metrics=None if metrics is None else tuple(
            _construct(item, directory, Metric, device) for item in _sequence(metrics, "evaluation.metrics")
        ),
    )


def _treatments(value: Any, directory: Path, device: str | None = None) -> tuple[TreatmentConfiguration, ...]:
    if value is None:
        return ()
    entries = ({"name": name, **dict(options)} for name, options in value.items()) if (
        isinstance(value, Mapping)
    ) else _sequence(value, "treatments")
    result = []
    for entry in entries:
        if isinstance(entry, TreatmentConfiguration):
            result.append(entry)
            continue
        if not isinstance(entry, Mapping):
            raise TypeError("Each treatment must be a mapping")
        _keys(entry, {"name", "attack_name", "environment"}, "treatment")
        options = dict(entry)
        options["environment"] = _configured_environment(options.get("environment", {}), directory, device)
        result.append(TreatmentConfiguration(**options))
    return tuple(result)


def _attack(value: Any, directory: Path, device: str | None = None) -> tuple[Attack, Mapping[str, Any] | None]:
    if isinstance(value, Attack):
        return value, None
    spec, directory = _mapping(value, directory, "Attack")
    _keys(spec, {"type", "options", "environment"}, "Attack")
    constructor, options = _constructor(spec, directory, device)
    attack = constructor(**options)
    if not isinstance(attack, Attack):
        raise TypeError("Attack constructor must return Attack")
    if "environment" in spec:
        attack.environment = _configured_environment(spec["environment"], directory, device)
    return attack, _options(spec.get("options", {}), directory, constructor, construct=False, device=device)


def _construct(value: Any, directory: Path, expected: type, device: str | None = None,
               *, time_step: float | None = None) -> Any:
    if isinstance(value, expected):
        return value
    spec, directory = _mapping(value, directory, expected.__name__)
    _keys(spec, {"type", "options"}, expected.__name__)
    constructor, options = _constructor(spec, directory, device)
    if (expected is Simulator and time_step is not None
            and "decision_period_us" in inspect.signature(constructor).parameters):
        options.setdefault("decision_period_us", seconds_to_microseconds(time_step))
    if time_step is not None and "time_step" not in options:
        parameter = inspect.signature(constructor).parameters.get("time_step")
        if parameter is not None and parameter.kind not in {
            inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD,
        }:
            options["time_step"] = time_step
    result = constructor(**options)
    if not isinstance(result, expected):
        raise TypeError(f"Constructor must return {expected.__name__}, got {type(result).__name__}")
    return result


def _avstack(value: Any, directory: Path, device: str | None = None) -> DrivingAdapter:
    """Build the per-run AVStack factory and its optional service bindings."""
    if isinstance(value, DrivingAdapter):
        return value
    spec, directory = _mapping(value, directory, "avstack")
    _keys(spec, {"type", "options", "observation_pipeline", "command_modes", "bindings"}, "avstack")
    constructor, options = _constructor(spec, directory, device)
    if isinstance(constructor, type) and not issubclass(constructor, AVStack):
        raise TypeError(f"avstack.type must name an AVStack class or a callable returning AVStack, "
                        f"got {constructor.__name__}")
    io_spec = spec.get("observation_pipeline")
    pipeline_constructor = None
    pipeline_options = {}
    pipeline_directory = directory
    if io_spec is not None and not isinstance(io_spec, ObservationPipeline):
        pipeline_spec, pipeline_directory = _mapping(io_spec, directory, "ObservationPipeline")
        _keys(pipeline_spec, {"type", "options"}, "ObservationPipeline")
        if "type" not in pipeline_spec:
            raise ValueError("A constructor requires type")
        pipeline_constructor = type_registry.resolve_type(pipeline_spec["type"])
        pipeline_options = _options(pipeline_spec.get("options", {}), pipeline_directory,
                                    pipeline_constructor, construct=False, device=device)
    modes = spec.get("command_modes")
    if modes is not None:
        modes = frozenset(_sequence(modes, "command_modes"))
        if modes - {"actuator", "trajectory"}:
            raise ValueError("command_modes must contain actuator and/or trajectory, or be empty")

    # A constructor that declares ``seed`` receives the run seed. Configuring it is an error.
    try:
        seeded = "seed" in inspect.signature(constructor).parameters
    except (TypeError, ValueError):
        seeded = False
    if seeded and "seed" in options:
        raise ValueError("avstack.options.seed is reserved: constructors declaring seed receive the run seed")

    def factory(seed: int) -> AVStack:
        avstack = constructor(**deepcopy(options), **({"seed": seed} if seeded else {}))
        if not isinstance(avstack, AVStack):
            raise TypeError("avstack.type must construct an AVStack")
        try:
            if io_spec is not None:
                pipeline = (io_spec if pipeline_constructor is None else
                            pipeline_constructor(**_options(pipeline_options, pipeline_directory,
                                                            pipeline_constructor, device=device)))
                if not isinstance(pipeline, ObservationPipeline):
                    raise TypeError("Constructor must return ObservationPipeline, "
                                    f"got {type(pipeline).__name__}")
                avstack.observation_pipeline = pipeline
            if modes is not None and avstack.command_modes != modes:
                raise ValueError("Configured command_modes differs from the AVStack declaration")
            return avstack
        except BaseException as error:
            try:
                avstack.close()
            except BaseException as cleanup_error:
                error.add_note(f"AVStack cleanup failed: {cleanup_error}")
            raise

    # Static metadata enables validation without constructing a model or calling user code.
    factory.avstack_type = constructor  # type: ignore[attr-defined]
    factory.avstack_options = MappingProxyType(deepcopy(options))  # type: ignore[attr-defined]
    bindings = spec.get("bindings")
    if bindings is None:
        return DrivingAdapter(factory)
    if not isinstance(bindings, Mapping):
        raise TypeError("avstack.bindings must be a mapping with type and options")
    _keys(bindings, {"type", "options"}, "avstack.bindings")
    bind, arguments = _constructor(bindings, directory, device)
    adapter = bind(factory, **arguments)
    if not isinstance(adapter, DrivingAdapter):
        raise TypeError("avstack.bindings must return DrivingAdapter")
    return adapter


def _hooks(value: Any, directory: Path, device: str | None = None) -> HookConfiguration:
    if value is None or isinstance(value, HookSet) or callable(value):
        return value
    entries = _sequence(value, "hooks")
    constructors: list[Callable[[], Hook]] = []
    for entry in entries:
        if isinstance(entry, Hook):
            def supplied_hook(entry: Hook = entry) -> Hook:
                return entry

            constructors.append(supplied_hook)
            continue
        if not isinstance(entry, Mapping):
            raise TypeError("Each hook must be Hook or a mapping")
        _keys(entry, {"stage", "type", "options", "native_hook", "imports"}, "hook")
        raw_stage = entry.get("stage")
        stage = (raw_stage if isinstance(raw_stage, str) and raw_stage.startswith("/")
                 else _name(raw_stage, "Hook stage"))
        imports = _sequence(entry.get("imports", ()), "hook imports")
        for module in imports:
            if not isinstance(module, str) or not module:
                raise ValueError("Hook imports must be module names")
            import_module(module)
        if ("type" in entry) == ("native_hook" in entry):
            raise ValueError("A hook requires exactly one of type and native_hook")
        if "native_hook" in entry:
            if "options" in entry or not isinstance(entry["native_hook"], Mapping):
                raise ValueError("native_hook takes the avstack hook configuration, without options")
            phase = stage.rsplit(".", 1)[-1]
            if phase not in {"pre", "post"}:
                raise ValueError("Native hooks require a .pre or .post stage")
            native_spec = deepcopy(entry["native_hook"])

            def native_hook(
                stage: str = stage, spec: Mapping[str, Any] = native_spec, phase: str = phase,
            ) -> Hook:
                return Hook(stage, NativeHook(spec, phase=phase))

            constructors.append(native_hook)
        else:
            constructor, options = _constructor(entry, directory, device)

            def user_hook(
                stage: str = stage, constructor: Callable[..., Any] = constructor,
                options: dict[str, Any] = options,
            ) -> Hook:
                return Hook(stage, constructor(**deepcopy(options)))

            constructors.append(user_hook)

    def factory(seed: int) -> HookSet:
        return HookSet((constructor() for constructor in constructors), seed=seed)

    return factory


def _mapping(value: Any, directory: Path, label: str) -> tuple[dict[str, Any], Path]:
    if isinstance(value, (str, Path)):
        path = _path(value, directory)
        with path.open(encoding="utf-8") as stream:
            value = yaml.safe_load(stream)
        directory = path.parent
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping or YAML path")
    return dict(value), directory


def _constructor(spec: Mapping[str, Any], directory: Path, device: str | None = None) -> tuple[Callable[..., Any], dict]:
    if "type" not in spec:
        raise ValueError("A constructor requires type")
    constructor = type_registry.resolve_type(spec["type"])
    return constructor, _options(spec.get("options", {}), directory, constructor, device=device)


def _parameter_annotations(constructor: Callable[..., Any]) -> dict[str, Any]:
    """Resolve each accepted parameter independently, without requiring unrelated hints."""
    signature_source = getattr(constructor, "__init__") if isinstance(constructor, type) else constructor
    try:
        parameters = inspect.signature(signature_source).parameters
    except (TypeError, ValueError):
        return {}
    source: Any = constructor
    while isinstance(source, partial):
        source = source.func
    if isinstance(source, type):
        source = getattr(source, "__init__")
    elif not inspect.isroutine(source):
        source = getattr(source, "__call__")
    source = inspect.unwrap(source)
    globalns = getattr(source, "__globals__", {})
    localns = dict(vars(constructor)) if isinstance(constructor, type) else {}
    if isinstance(constructor, type):
        localns[constructor.__name__] = constructor
    annotations = {}
    for name, parameter in parameters.items():
        annotation = parameter.annotation
        if (annotation is inspect.Parameter.empty or
                parameter.kind in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}):
            continue
        try:
            annotations[name] = get_type_hints(
                SimpleNamespace(__annotations__={name: annotation}),
                globalns=globalns, localns=localns, include_extras=True,
            )[name]
        except Exception as error:
            if "Path" in str(annotation):
                raise ValueError(
                    f"Cannot resolve path annotation for {constructor!r}.{name}: {annotation}. "
                    "Import Path or os.PathLike at runtime in the defining module."
                ) from error
    return annotations


def _resolve_path_argument(value: Any, annotation: Any, directory: Path) -> Any:
    origin = get_origin(annotation)
    arguments = get_args(annotation)
    if origin is Annotated:
        return _resolve_path_argument(value, arguments[0], directory)
    if origin in {Union, UnionType}:
        for alternative in arguments:
            value = _resolve_path_argument(value, alternative, directory)
        return value
    path_type = origin or annotation
    if isinstance(path_type, type) and issubclass(path_type, PathLike):
        if isinstance(value, (str, Path)):
            if isinstance(value, str) and "://" in value:
                return value
            return str(_path(value, directory))
        return value
    if origin in {Sequence, list, tuple} and isinstance(value, (list, tuple)) and arguments:
        annotations = (arguments if origin is tuple and arguments[-1] is not Ellipsis else
                       (arguments[0],) * len(value))
        values = [_resolve_path_argument(item, annotation, directory)
                  for item, annotation in zip(value, annotations)]
        values.extend(deepcopy(value[len(values):]))
        return tuple(values) if isinstance(value, tuple) else values
    return value


def _options(value: Any, directory: Path, constructor: Callable[..., Any], *,
             construct: bool = True, device: str | None = None) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("Constructor options must be a mapping")
    annotations = _parameter_annotations(constructor)

    def resolve(item: Any) -> Any:
        if isinstance(item, Mapping):
            # A nested mapping is a constructor when its type is a built-in class name or user
            # code. Native configurations whose type is another registry's name pass through.
            kind = item.get("type")
            if isinstance(kind, str) and (type_registry.is_builtin_type_name(kind) or ":" in kind):
                _keys(item, {"type", "options"}, "nested constructor")
                nested_constructor = type_registry.resolve_type(kind)
                arguments = _options(item.get("options", {}), directory, nested_constructor,
                                     construct=construct, device=device)
                if not construct:
                    return {"type": item["type"], "options": arguments}
                return nested_constructor(**arguments)
            return {name: resolve(entry) for name, entry in item.items()}
        if isinstance(item, (list, tuple)):
            values = [resolve(entry) for entry in item]
            return tuple(values) if isinstance(item, tuple) else values
        return deepcopy(item)

    options = {key: _resolve_path_argument(resolve(item), annotations.get(key), directory)
               for key, item in value.items()}
    if device is not None and "device" not in options:
        try:
            parameter = inspect.signature(constructor).parameters.get("device")
        except (TypeError, ValueError):
            parameter = None
        if parameter is not None and parameter.kind not in {
            inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD,
        }:
            options["device"] = device
    return options


def _path(value: str | PathLike[str], directory: Path) -> Path:
    path = Path(value).expanduser()
    return (directory / path).resolve() if not path.is_absolute() else path


def _environment_override(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a layer without turning an omitted sensors key into an explicit removal."""
    from avsectester.closed_loop.environment import normalize_environment

    normalized = normalize_environment(value)
    return {key: normalized[key] for key in value}


def _configured_environment(value: Mapping[str, Any] | None, directory: Path,
                            device: str | None = None) -> dict[str, Any]:
    """Resolve corruption constructor arguments while retaining the environment declaration."""
    from avsectester.closed_loop.sensor_corruptions import CORRUPTIONS

    result = _environment_override({} if value is None else value)
    if "sensors" in result:
        for specification in result["sensors"]:
            kind = specification["type"]
            constructor = (type_registry.resolve_type(kind) if ":" in kind else CORRUPTIONS[kind])
            specification["options"] = _options(specification["options"], directory, constructor, device=device)
    return result


def _keys(value: Mapping[str, Any], allowed: set[str], label: str) -> None:
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"Unknown {label} keys: {sorted(unknown)}")


def _name(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or value in {".", ".."} or "/" in value or "\\" in value:
        raise ValueError(f"{label} must be a nonempty name without path separators")
    return value


def _sequence(value: Any, label: str) -> tuple:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"{label} must be a sequence")
    return tuple(value)


__all__ = [
    'HookConfiguration',
    'TreatmentConfiguration',
    'RunsConfiguration',
    'ExperimentConfiguration',
    'SelectionConfiguration',
    'load_configuration',
    'load_selection_configuration',
]
