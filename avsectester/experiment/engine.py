"""Prepare attacks and run every treatment over shared experiment segments."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import logging
import shutil
from pathlib import Path
from typing import Any

from avsectester.attacks import OfflineContext, OfflineReport
from avsectester.segments import ScenarioSegment, SegmentFile, SegmentTarget, encode_segment
from avsectester.datasets import ScenarioStart
from avsectester.data_types import Unavailable, is_external_control
from avsectester.validation import require_nonnegative_integer
from avsectester.attacks.runtime import AttackRuntime
from avsectester.closed_loop.environment import merge_environments, validate_environment
from avsectester.execution.frame_data_cache import FrameDataCache, frame_data_source_key
from avsectester.closed_loop.hooks import HookSet
from avsectester.execution.runner import ClosedLoopRunner, RunRequest
from avsectester.execution.services import (
    ClosedLoopServices, create_avstack, create_simulator_runtime, ensure_fresh, stop_unstarted_attacks,
)
from avsectester.closed_loop.simulators.base import DeploymentPlan, Initialization
from avsectester.runlog import Recorder, RunLog
from avsectester.maps import ScenarioMap

from .config import ExperimentConfiguration, TreatmentConfiguration, load_configuration
from .configuration_summary import type_name
from .models import ExperimentResult, PreparedExperiment, TreatmentResult, preparation_record
from .output_directory import (
    artifact_sources, check_segment_source, segment_source,
    run_directory, stored_repeat, load_prepared, load_preparation_progress, save_preparation_progress,
    save_completed_artifact,
    recorded_data_equal, offline_report_directory, incomplete_offline_report_directory, read_treatment_log,
)

logger = logging.getLogger(__name__)


def _hooks(spec: Any, seed: int) -> HookSet:
    value = spec(seed) if callable(spec) else spec
    if value is None:
        return HookSet(seed=seed)
    if not isinstance(value, HookSet):
        raise TypeError("A hook factory must return HookSet")
    # The experiment seed controls hooks and sensor environments together. Copy only the
    # configuration shell: caller-supplied handlers retain their documented reset lifecycle.
    result = value.with_hooks(())
    result.seed = seed
    return result


def validate_configuration_environment(config: ExperimentConfiguration) -> None:
    """Check every enabled environment before preparation can create a world."""
    validate_environment(config.runs.environment, config.simulator)
    for name, attack in config.attacks.items():
        if not isinstance(attack.environment, Mapping):
            raise TypeError(f"Attack {name!r} environment must be a mapping")
        validate_environment(merge_environments(config.runs.environment, attack.environment), config.simulator)
    for treatment in config.runs.treatments:
        attack = config.attacks[treatment.attack_name] if treatment.attack_name is not None else None
        validate_environment(merge_environments(
            config.runs.environment, attack.environment if attack is not None else {}, treatment.environment,
        ), config.simulator)


def _invalid_segment(index: int, segment: ScenarioSegment, error: Exception) -> ValueError:
    return ValueError(f"Segment {index} ({segment.scenario_id}, "
                      f"{segment.start.position}–{segment.stop.position}): {error}")


def _deployment_plan(configuration: ExperimentConfiguration) -> DeploymentPlan:
    attack_ticks = 0
    for index, segment in enumerate(configuration.scenario_segments):
        for name, attack in configuration.attacks.items():
            try:
                ticks = attack.deployment_ticks(segment)
                require_nonnegative_integer(ticks, f"Attack {name!r} deployment_ticks")
            except Exception as error:
                raise _invalid_segment(index, segment, error) from error
            attack_ticks = max(attack_ticks, ticks)
    hook_ticks = 0
    for seed in configuration.runs.seeds:
        ticks = _hooks(configuration.hooks, seed).setup_ticks
        require_nonnegative_integer(ticks, "Hook setup_ticks")
        hook_ticks = max(hook_ticks, ticks)
    return DeploymentPlan(attack_ticks + hook_ticks)


def _validate_configuration(configuration: ExperimentConfiguration) -> None:
    validate_configuration_environment(configuration)
    segments = configuration.scenario_segments
    if not segments:
        raise ValueError("Preparing an experiment requires at least one segment")
    if isinstance(configuration.segments, SegmentFile):
        declared_type = configuration.segments.dataset_type
        dataset_type = type_name(configuration.dataset)
        if declared_type != dataset_type:
            raise ValueError(f"Segment file dataset_type {declared_type!r} does not match "
                             f"the configured dataset type {dataset_type!r}")
    configured_targets = [
        (f"Attack {name!r}", attack.target_type) for name, attack in configuration.attacks.items()
    ] + [
        (f"Metric {type(metric).__name__!r}", metric.target_type)
        for metric in configuration.evaluation.metrics or ()
    ]
    for label, target in configured_targets:
        if target is not None and (not isinstance(target, type) or not issubclass(target, SegmentTarget)):
            raise TypeError(f"{label} target_type must be a SegmentTarget class or None")
    for index, segment in enumerate(segments):
        for label, target in configured_targets:
            if target is not None and not isinstance(segment.target, target):
                error = ValueError(f"{label} requires {target.__name__}, got {type(segment.target).__name__}")
                raise _invalid_segment(index, segment, error)

    # Service construction checks component compatibility without creating a runtime or reading data.
    with ClosedLoopServices(configuration.dataset, configuration.simulator, configuration.avstack,
                            timing=configuration.runs.timing):
        pass


def _validate_dataset(configuration: ExperimentConfiguration) -> DeploymentPlan:
    segments = configuration.scenario_segments
    scenario_ids = {scenario.id for scenario in configuration.dataset.scenarios()}
    for index, segment in enumerate(segments):
        try:
            if segment.scenario_id not in scenario_ids:
                raise ValueError(f"Unknown scenario {segment.scenario_id!r}")
            frames = configuration.dataset.decision_window(
                segment.scenario_id, segment.start, segment.decision_steps)
            if frames[-1] != segment.stop:
                raise ValueError("Segment stop does not match the dataset terminal frame")
        except Exception as error:
            raise _invalid_segment(index, segment, error) from error

    deployment = _deployment_plan(configuration)
    timing = configuration.runs.timing
    with ClosedLoopServices(
        configuration.dataset, configuration.simulator, configuration.avstack,
        deployment=deployment, timing=timing,
    ) as services, services.session(configuration.runs.seeds[0]) as session:
        for index, segment in enumerate(segments):
            try:
                if not session.can_start_at(segment.start.position):
                    raise ValueError(f"Cannot start with shared deployment budget {deployment.ticks}: "
                                     "insufficient recorded history or deployment window")
                start = configuration.dataset.scenario_start(segment.scenario_id, segment.start)
                configuration.simulator.validate_start_timing(start, timing)
                configuration.simulator.validate_startup(start, timing.force_gt_duration_us)
            except Exception as error:
                raise _invalid_segment(index, segment, error) from error
    return deployment


@dataclass(frozen=True)
class _Validation:
    deployment: DeploymentPlan
    prepared: PreparedExperiment | None = None
    progress: tuple[PreparedExperiment, tuple[str, ...]] | None = None


def _validate(configuration: ExperimentConfiguration, resume: bool) -> _Validation:
    """Check configuration, segment membership, startup and any saved preparation."""
    _validate_configuration(configuration)
    output = configuration.runs.output
    if output is not None:
        if output.exists() and not output.is_dir():
            raise ValueError(f"Preparation output is not a directory: {output}")
        if not resume and any(
            (output / name).exists() for name in
            ("prepared.json", "preparation-progress.json", "attacks", "runs",
             "offline_report.html", "evaluation_report.html")
        ):
            raise ValueError(f"Preparation output already exists: {output}")
    segment_source(configuration)
    deployment = _validate_dataset(configuration)
    progress = None
    if output is not None and resume:
        if (output / "prepared.json").is_file():
            return _Validation(deployment, prepared=load_prepared(configuration, output))
        if (output / "preparation-progress.json").is_file():
            progress = load_preparation_progress(configuration, output)
    completed = () if progress is None else progress[1]
    for name, directory in configuration.artifacts.items():
        if name not in completed and not directory.is_dir():
            raise ValueError(f"artifacts.{name} must be an existing directory: {directory}")
    return _Validation(deployment, progress=progress)


def _uses_prepared_references(config: ExperimentConfiguration) -> bool:
    # An external controller runs during execution, so execution must not replay the recipe.
    return is_external_control(config.simulator.command_modes)


def _prepare_origin_references(prepared: PreparedExperiment, cache: FrameDataCache) -> PreparedExperiment:
    config = prepared.configuration
    if not _uses_prepared_references(config) or not prepared.segments:
        return prepared
    deployment = prepared.deployment
    if deployment is None:
        raise ValueError("Preparing origin references requires the shared deployment plan")
    starts = {segment.scenario_id: segment.start for segment in prepared.segments}
    initializations = {scene: dict(values) for scene, values in prepared.initializations.items()}
    changed = False
    # Complete the reference scan before an external controller is allowed to publish.
    with ClosedLoopServices(
        config.dataset, config.simulator, frame_data_cache=cache, deployment=deployment,
        timing=config.runs.timing,
    ) as services:
        for seed in config.runs.seeds:
            with services.session(seed) as session:
                for scene, frame in starts.items():
                    start = config.dataset.scenario_start(scene, frame)
                    if start.kind != "CarlaDataset":
                        continue
                    key = frame_data_source_key(
                        start, config.simulator.identity, config.runs.environment, deployment.ticks, seed)
                    entries = initializations.setdefault(scene, {})
                    cached = entries.get(str(seed))
                    if isinstance(cached, Initialization) and cached.provenance.get("source_key") == key:
                        continue
                    config.simulator.validate_startup(start, config.runs.timing.force_gt_duration_us)
                    try:
                        reference = session.initialization(start, config.runs.environment)
                        assert reference is not None
                        entries[str(seed)] = replace(reference, provenance={**reference.provenance, "source_key": key})
                    except Exception as error:
                        if config.runs.strict:
                            raise
                        entries[str(seed)] = Unavailable(f"{type(error).__name__}: {error}")
                    changed = True
    return replace(prepared, initializations=initializations) if changed else prepared


class Experiment:
    """The offline and online experiment phases over a supplied segment collection.

    Configuration loading creates descriptions and factories, not a driving run. Preparation
    owns its services and closes them. Execution creates and closes fresh simulator and AVStack
    instances for every named treatment, including clean.
    """

    @staticmethod
    def validate_configuration(config: ExperimentConfiguration | Mapping[str, Any] | str | Path) -> None:
        """Check component settings, segment types and targets without reading dataset contents."""
        _validate_configuration(load_configuration(config))

    @staticmethod
    def validate(config: ExperimentConfiguration | Mapping[str, Any] | str | Path,
                 resume: bool = False) -> None:
        """Validate preparation inputs without creating a runtime or connecting to services.

        Segments are checked against the dataset, configured targets, shared deployment budget and
        simulator start requirements. Pending imported artifacts require source directories. Resuming
        also checks the saved preparation configuration.
        """
        _validate(load_configuration(config), resume)

    @staticmethod
    def prepare(config: ExperimentConfiguration | Mapping[str, Any] | str | Path,
                resume: bool = False) -> PreparedExperiment:
        """Validate segments and save offline output or artifacts loaded from configured directories."""
        configuration = load_configuration(config)
        validated = _validate(configuration, resume)
        output = configuration.runs.output
        cache = FrameDataCache()
        if validated.prepared is not None:
            prepared = _prepare_origin_references(validated.prepared, cache)
            if prepared is not validated.prepared and output is not None:
                prepared.save(output)
            return prepared
        seed = configuration.runs.seeds[0]
        if validated.progress is not None:
            prepared, completed_names = validated.progress
            completed = list(completed_names)
            deployment = prepared.deployment
            if deployment is None:
                raise ValueError("Preparation progress requires a deployment budget")
        else:
            deployment = validated.deployment
            segment_file = configuration.segments if isinstance(configuration.segments, SegmentFile) else None
            prepared = PreparedExperiment(
                configuration, configuration.scenario_segments, {},
                selections=() if segment_file is None else segment_file.selections,
                preparation=preparation_record(configuration), deployment=deployment,
                segments_source=segment_source(configuration),
                artifact_sources=artifact_sources(configuration),
            )
            completed = []
            if output is not None:
                save_preparation_progress(prepared, output, completed)
        artifacts = dict(prepared.artifacts)
        reports = dict(prepared.offline_reports)
        prepared = replace(prepared, artifacts=artifacts, offline_reports=reports)
        logger.info("preparing %d attack(s) over %d segment(s)",
                    len(configuration.attacks), len(prepared.segments))
        training = tuple(segment for segment in prepared.segments if segment.part in (None, "train"))
        validation = tuple(segment for segment in prepared.segments if segment.part == "validation")
        for position, (name, attack) in enumerate(configuration.attacks.items(), start=1):
            if name in completed:
                logger.info("offline preparation %d/%d: attack %r already prepared, skipping",
                            position, len(configuration.attacks), name)
                continue
            logger.info("offline preparation %d/%d: attack %r",
                        position, len(configuration.attacks), name)
            report_root = None if output is None else offline_report_directory(output, name)
            if output is not None and report_root is not None and report_root.exists():
                archive_root = incomplete_offline_report_directory(output, name)
                archive_root.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                archive = archive_root / stamp
                suffix = 1
                while archive.exists():
                    archive = archive_root / f"{stamp}-{suffix}"
                    suffix += 1
                report_root.rename(archive)
            report = OfflineReport(None if report_root is None else report_root / "files")
            reports[name] = report
            if report.directory is not None:
                report.directory.mkdir(parents=True, exist_ok=True)
            try:
                source = configuration.artifacts.get(name)
                if source is not None:
                    report.set_value("artifact_source", str(source), description="Supplied artifact directory")
                    artifacts[name] = attack.load_artifacts(source)
                else:
                    environment = merge_environments(configuration.runs.environment, attack.environment)
                    with ClosedLoopServices(
                        configuration.dataset, configuration.simulator, configuration.avstack,
                        cache, deployment=deployment,
                        timing=configuration.runs.timing,
                    ) as services:
                        artifacts[name] = attack.run_offline(OfflineContext(
                            services, training, seed, environment, deployment, validation, report,
                        ))
            except BaseException as error:
                report.status = "failed"
                try:
                    if output is not None and report_root is not None:
                        report.save(report_root)
                        from .html_report import write_offline_html

                        write_offline_html(output)
                except BaseException as report_error:
                    error.add_note(
                        "Failed to save the partial offline report: "
                        f"{type(report_error).__name__}: {report_error}"
                    )
                raise
            report.status = "completed"
            completed.append(name)
            if output is not None:
                save_completed_artifact(prepared, name, output, completed)
        prepared = _prepare_origin_references(prepared, cache)
        if output is not None:
            prepared.save(output)
        return prepared

    @staticmethod
    def execute(prepared: PreparedExperiment, resume: bool = False) -> ExperimentResult:
        """Execute unit/seed groups, retaining matching completed runs when resuming."""
        if not isinstance(prepared, PreparedExperiment):
            raise TypeError("Experiment.execute requires PreparedExperiment with loaded artifacts")
        if set(prepared.artifacts) != set(prepared.configuration.attacks):
            raise ValueError("PreparedExperiment requires artifacts for every attack before execution")
        output = prepared.configuration.runs.output
        if output is not None and not resume and (output / "runs").exists():
            raise ValueError(f"Run output already exists: {output / 'runs'}")
        validate_configuration_environment(prepared.configuration)
        if resume:
            check_segment_source(prepared.configuration, prepared.segments_source)
        return _Execution(prepared, resume=resume).run()


@dataclass(frozen=True)
class _Group:
    index: int
    segment: ScenarioSegment
    seed: int
    decision_steps: int
    repeat: int


@dataclass(frozen=True)
class _Treatment:
    configuration: TreatmentConfiguration
    hooks: HookSet
    attack_runtime: AttackRuntime | None
    setup_ticks: int


def _validate_setup_ticks(value: int) -> None:
    """Reject malformed participant declarations before computing a shared window."""
    require_nonnegative_integer(value, "setup_ticks")


class _Execution:
    """Resources and failure accounting for one execute call, never retained by the config."""

    def __init__(self, prepared: PreparedExperiment, *, resume: bool = False) -> None:
        self.prepared = prepared
        self.resume = resume
        self.configuration = prepared.configuration
        self.cache = FrameDataCache()
        self.runs: list[TreatmentResult] = []
        required_ticks = _deployment_plan(self.configuration).ticks
        self.deployment = prepared.deployment or DeploymentPlan(required_ticks)
        if self.deployment.ticks < required_ticks:
            raise ValueError("Saved deployment budget is smaller than the configured requirement")

    def _description(self, group: _Group, treatment: TreatmentConfiguration,
                     deployment: DeploymentPlan | None = None) -> tuple[dict[str, Any], Path | None]:
        config = self.configuration
        attack = config.attacks[treatment.attack_name] if treatment.attack_name is not None else None
        environment = merge_environments(
            config.runs.environment, attack.environment if attack is not None else {},
            treatment.environment,
        )
        destination = None
        repeat = stored_repeat(config.runs.repeats, group.repeat)
        if config.runs.output is not None:
            destination = run_directory(config.runs.output, group.index,
                                        group.seed, treatment.name, repeat)
        metadata: dict[str, Any] = {
            "attack_name": treatment.attack_name, "segment_index": group.index,
            "segment": encode_segment(group.segment), "treatment": treatment.name, "seed": group.seed,
            "environment": environment, "decision_steps": group.decision_steps,
            "selected_decision_steps": group.segment.decision_steps,
        }
        if deployment is not None:
            metadata["deployment_ticks"] = deployment.ticks
        if repeat is not None:
            metadata["repeat"] = repeat
        return metadata, destination

    def _failed(self, group: _Group, treatment: TreatmentConfiguration, error: Exception,
                deployment: DeploymentPlan | None = None) -> None:
        metadata, destination = self._description(group, treatment, deployment)
        log = getattr(error, "run_log", None)
        if log is None:
            recorder = None
            try:
                recorder = Recorder(path=destination, metadata=metadata, retain_steps=destination is None)
                recorder.record_event("failure", error_type=type(error).__name__, message=str(error))
                log = recorder.finish(status="failed")
            except Exception as storage_error:
                error.add_note(f"Failure log could not be saved: {storage_error!r}")
                if recorder is not None:
                    try:
                        recorder.abort()
                    except Exception as cleanup_error:
                        error.add_note(f"Failure log cleanup also failed: {cleanup_error!r}")
                log = RunLog(metadata=metadata, status="failed")
        self.runs.append(TreatmentResult(
            treatment.attack_name, group.index, group.segment, treatment.name, group.seed, log,
            f"{type(error).__name__}: {error}", repeat=group.repeat,
        ))
        if self.configuration.runs.strict:
            raise error

    def _treatments(self, group: _Group, configurations: tuple[TreatmentConfiguration, ...],
                    scenario_map: ScenarioMap | Unavailable) -> tuple[_Treatment, ...]:
        config = self.configuration
        result = []
        for treatment in configurations:
            runtime = None
            try:
                hooks = _hooks(config.hooks, group.seed)
                runtime = None
                if treatment.attack_name is not None:
                    runtime = config.attacks[treatment.attack_name].create_runtime(
                        group.segment, self.prepared.artifacts[treatment.attack_name], scenario_map)
                    if not isinstance(runtime, AttackRuntime):
                        raise TypeError("Attack.create_runtime must return AttackRuntime")
                    ensure_fresh(runtime)
                    _validate_setup_ticks(runtime.setup_ticks)
                _validate_setup_ticks(hooks.setup_ticks)
                declared_ticks = (config.attacks[treatment.attack_name].deployment_ticks(group.segment)
                                  if treatment.attack_name is not None else 0)
                _validate_setup_ticks(declared_ticks)
                if runtime is not None and runtime.setup_ticks > declared_ticks:
                    raise ValueError("AttackRuntime.setup_ticks exceeds Attack.deployment_ticks declaration")
                ticks = hooks.setup_ticks + (declared_ticks if runtime is not None else 0)
                result.append(_Treatment(treatment, hooks, runtime, ticks))
            except BaseException as error:
                stop_unstarted_attacks((runtime,), group.segment.start, error)
                if not isinstance(error, Exception):
                    for pending in result:
                        stop_unstarted_attacks((pending.attack_runtime,), group.segment.start, error)
                    raise
                if config.runs.strict:
                    for pending in result:
                        stop_unstarted_attacks((pending.attack_runtime,), group.segment.start, error)
                self._failed(group, treatment, error)
        return tuple(result)

    def _initialize_group(self, group: _Group,
                          deployment: DeploymentPlan) -> tuple[ScenarioStart, Any]:
        config = self.configuration
        segment = group.segment
        start = config.dataset.scenario_start(segment.scenario_id, segment.start)
        initialization = None
        if start.kind == "CarlaDataset":
            if _uses_prepared_references(config):
                reference = self.prepared.initializations.get(start.scenario_id, {}).get(str(group.seed))
                if isinstance(reference, Unavailable):
                    raise RuntimeError(f"Preparing the origin reference failed: {reference.reason}")
                key = frame_data_source_key(
                    start, config.simulator.identity, config.runs.environment, deployment.ticks, group.seed)
                if not isinstance(reference, Initialization) or reference.provenance.get("source_key") != key:
                    raise ValueError(
                        f"No matching prepared origin reference for {start.scenario_id!r} and seed {group.seed}. "
                        "Resume preparation with the external controller stopped."
                    )
                return start, reference
            # Resolve this seed's actual spawns once. The cache key includes the recipe,
            # simulator, seed, base environment and the shared deployment window.
            with ClosedLoopServices(
                config.dataset, config.simulator, frame_data_cache=self.cache, deployment=deployment,
                timing=config.runs.timing,
            ) as services, services.session(group.seed) as session:
                initialization = session.initialization(start, config.runs.environment)
        return start, initialization

    def _run_treatment(self, group: _Group, treatment: _Treatment,
                       start: ScenarioStart, initialization: Any, deployment: DeploymentPlan) -> None:
        config = self.configuration
        logger.info("rollout: treatment=%s segment=%d seed=%d (%d decision steps)",
                    treatment.configuration.name, group.index, group.seed, group.decision_steps)
        metadata, destination = self._description(group, treatment.configuration, deployment)
        runner_owns_attack = False
        try:
            with ExitStack() as resources:
                simulator_runtime = create_simulator_runtime(config.simulator, group.seed, resources)
                avstack = create_avstack(config.avstack, group.seed, resources)
                request = RunRequest(
                    group.decision_steps, hooks=treatment.hooks,
                    attacks=(treatment.attack_runtime,) if treatment.attack_runtime is not None else (),
                    recording=config.runs.recording, output_path=destination,
                    retain_steps=destination is None,
                    retain_sensor_data=destination is None, metadata=metadata,
                    start=deepcopy(start), initialization=deepcopy(initialization),
                    deployment=deployment, environment=metadata["environment"],
                    timing=config.runs.timing,
                )
                runner_owns_attack = True
                log = ClosedLoopRunner().run(simulator_runtime, avstack, request,
                                             release_owned_resources=resources.close)
            self.runs.append(TreatmentResult(
                treatment.configuration.attack_name, group.index, group.segment, treatment.configuration.name,
                group.seed, log, repeat=group.repeat,
            ))
        except BaseException as error:
            if not runner_owns_attack:
                stop_unstarted_attacks((treatment.attack_runtime,), group.segment.start, error)
            if not isinstance(error, Exception):
                raise
            self._failed(group, treatment.configuration, error, deployment)

    def _run_group(self, group: _Group, scenario_map: ScenarioMap | Unavailable) -> None:
        runs = self.configuration.runs
        repeat = stored_repeat(runs.repeats, group.repeat)
        pending_configurations = []
        for specification in runs.treatments:
            destination = None
            if runs.output is not None:
                destination = run_directory(runs.output, group.index,
                                            group.seed, specification.name, repeat)
            if self.resume and destination is not None and (destination.exists() or destination.is_symlink()):
                retained = None
                try:
                    log = RunLog.read(destination, load_records=False)
                    expected, _ = self._description(group, specification, self.deployment)
                    if log.status == "completed" and all(
                        key in log.metadata and recorded_data_equal(log.metadata[key], value)
                        for key, value in expected.items()
                    ):
                        retained = TreatmentResult(specification.attack_name, group.index, group.segment,
                                                   specification.name, group.seed, log, repeat=group.repeat)
                except Exception:
                    pass
                if retained is not None:
                    self.runs.append(retained)
                    continue
                if destination.is_symlink() or not destination.is_dir():
                    destination.unlink()
                else:
                    shutil.rmtree(destination)
            pending_configurations.append(specification)
        if not pending_configurations:
            return
        treatments = self._treatments(group, tuple(pending_configurations), scenario_map)
        if not treatments:
            return
        deployment = self.deployment
        try:
            if any(treatment.setup_ticks > deployment.ticks for treatment in treatments):
                raise ValueError("Treatment deployment exceeds the shared offline and execution budget")
            start, initialization = self._initialize_group(group, deployment)
        except BaseException as error:
            for treatment in treatments:
                stop_unstarted_attacks((treatment.attack_runtime,), group.segment.start, error)
            if not isinstance(error, Exception):
                raise
            for treatment in treatments:
                self._failed(group, treatment.configuration, error, deployment)
            return
        for index, treatment in enumerate(treatments):
            try:
                self._run_treatment(group, treatment, start, initialization, deployment)
            except BaseException as error:
                for pending in treatments[index + 1:]:
                    stop_unstarted_attacks((pending.attack_runtime,), group.segment.start, error)
                raise

    def run(self) -> ExperimentResult:
        runs = self.configuration.runs
        scenario_maps: dict[str, ScenarioMap | Unavailable] = {}
        for segment in self.prepared.segments:
            if segment.scenario_id not in scenario_maps:
                scenario_map = self.configuration.dataset.scenario_map(segment.scenario_id)
                if not isinstance(scenario_map, (ScenarioMap, Unavailable)):
                    raise TypeError("Dataset.scenario_map must return ScenarioMap or Unavailable")
                scenario_maps[segment.scenario_id] = scenario_map
        if runs.output is not None:
            from .output_directory import save_scenario_maps

            save_scenario_maps(scenario_maps, runs.output)
        execution = list(self.configuration.execution_segments())
        logger.info("executing %d segment(s) x %d seed(s) x %d repeat(s)",
                    len(execution), len(runs.seeds), runs.repeats)
        for index, segment in execution:
            steps = segment.decision_steps
            if runs.decision_steps is not None:
                steps = min(steps, runs.decision_steps)
            logger.info("segment %d: scenario=%s part=%s decision_steps=%d",
                        index, segment.scenario_id, segment.part, steps)
            for seed in runs.seeds:
                for repeat in range(runs.repeats):
                    self._run_group(_Group(index, segment, seed, steps, repeat),
                                    scenario_maps[segment.scenario_id])
        # Restore evidence only after the last treatment has released its runtime.
        for index, result in enumerate(self.runs):
            if result.log.path is not None:
                log, stored_error = read_treatment_log(result.log.path, result.log.metadata)
                error = result.error if result.error is not None else stored_error
                self.runs[index] = replace(result, log=log, error=error)
        return ExperimentResult(tuple(self.runs), self.prepared.selections, scenario_maps=scenario_maps)


__all__ = [
    'Experiment',
]
