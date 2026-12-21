"""Preparation and execution are tested as complete public workflows."""

from dataclasses import asdict, replace
import json
import hashlib
from shutil import copytree

import numpy as np
import pytest

from avsectester.closed_loop.avstacks.driving_adapter import DrivingAdapter
from avsectester.closed_loop.avstacks.implemented.external import ExternalAVStack
from avsectester.closed_loop.hooks import Hook, HookSet
from avsectester.closed_loop.simulators.implemented.carla import CarlaSimulator
from avsectester.closed_loop.timing import HistoryRequirement, TimingConfiguration
from avsectester.datasets.implemented.carla import CarlaDataset
from avsectester.experiment import (
    ConfigurationMismatchError, Experiment, ExperimentConfiguration, ExperimentResult, PreparedExperiment,
    RunsConfiguration, TreatmentConfiguration, evaluate,
)
from avsectester.evaluation import EvaluationConfiguration
from avsectester.evaluation.implemented.stop_sign import StopLineMetrics
from avsectester.maps import ScenarioMap
from avsectester.segments import (
    ScenarioSegment, SelectionRecord, StopSignTarget, encode_segment, load_segments, save_segments,
)
from tests.fakes import (
    CarlaNativeBoundary, ConstantAVStack, MemoryDataset, MemorySimulator, MinimalAttack,
    dataset_segments, write_test_segments,
)


def configuration(attack, *, dataset=None, segments=None, max_segments=2, treatments=(), **options):
    dataset = dataset or MemoryDataset()
    if segments is None:
        segments = dataset_segments(dataset, max_segments=max_segments)
    return ExperimentConfiguration(
        dataset, MemorySimulator(),
        DrivingAdapter(lambda seed: ConstantAVStack()), {"probe": attack},
        segments=segments, runs=RunsConfiguration(treatments=treatments, **options),
    )


def test_validate(tmp_path):
    dataset = MemoryDataset()
    segment, *_ = dataset_segments(dataset)
    source = tmp_path / "segments.json"
    write_test_segments(source, dataset, (segment,))
    segments = load_segments(source)
    config = replace(
        configuration(MinimalAttack(), dataset=dataset, segments=segments),
        simulator=MemorySimulator(runtime_error="runtime must not be created during validation"),
    )
    assert Experiment.validate(config) is None

    wrong_type = tmp_path / "wrong-type.json"
    save_segments(
        (segment,), wrong_type, dataset_type="user.data:OtherDataset",
        dataset_configuration={}, selection_configuration={},
        selections=(SelectionRecord("scene", "selected"),),
    )
    with pytest.raises(ValueError, match="dataset_type.*does not match"):
        Experiment.validate(replace(config, segments=load_segments(wrong_type)))

    class StopSignAttack(MinimalAttack):
        target_type = StopSignTarget

    with pytest.raises(ValueError, match="Segment 0.*Attack 'probe' requires StopSignTarget"):
        Experiment.validate(replace(config, attacks={"probe": StopSignAttack()}))
    with pytest.raises(ValueError, match="Segment 0.*Metric .*StopLineMetrics.*requires StopSignTarget"):
        Experiment.validate(replace(config, evaluation=EvaluationConfiguration((StopLineMetrics(),))))
    strict_history = DrivingAdapter(lambda seed: ConstantAVStack(), history=HistoryRequirement(samples=2))
    with pytest.raises(ValueError, match="Segment 0.*insufficient recorded history"):
        Experiment.validate(replace(config, avstack=strict_history))

    invalid = ScenarioSegment("absent", replace(segment.start, scenario_id="absent"),
                              replace(segment.stop, scenario_id="absent"))
    with pytest.raises(ValueError, match="Segment 0.*Unknown scenario"):
        Experiment.validate(replace(config, segments=(invalid,)))
    wrong_stop = replace(segment, stop=replace(segment.stop, timestamp=segment.stop.timestamp + .1))
    with pytest.raises(ValueError, match="Segment 0.*stop does not match the dataset terminal frame"):
        Experiment.validate(replace(config, segments=(wrong_stop,)))

    unavailable_start = replace(config, simulator=MemorySimulator(start_error="Recorded start is unavailable"))
    with pytest.raises(ValueError, match="Segment 0.*Recorded start is unavailable"):
        Experiment.validate(unavailable_start)
    short_recording = replace(
        config, runs=replace(config.runs, timing=TimingConfiguration(force_gt_duration_us=700_000)),
    )
    with pytest.raises(ValueError, match="Segment 0.*does not cover the force-GT interval"):
        Experiment.validate(short_recording)
    with pytest.raises(ValueError, match="at least one segment"):
        Experiment.validate(replace(config, segments=()))


def test_validate_configuration_checks_declared_types_without_reading_data():
    dataset = MemoryDataset(scenarios_error="configuration validation must not access the dataset")
    config = configuration(MinimalAttack(), dataset=dataset, segments=dataset_segments(MemoryDataset()))
    assert Experiment.validate_configuration(config) is None

    class InvalidTargetAttack(MinimalAttack):
        target_type = str

    incompatible = replace(config, attacks={"probe": InvalidTargetAttack()})
    with pytest.raises(TypeError, match="Attack 'probe' target_type must be a SegmentTarget class or None"):
        Experiment.prepare(incompatible)


def test_prepare(tmp_path):
    class PreparationAttack(MinimalAttack):
        def run_offline(self, context):
            return {"asset": self.assets, "origins": [
                (segment.scenario_id, segment.start.position, segment.stop.position)
                for segment in context.segments
            ]}

    dataset = MemoryDataset(scenario_ids=("first", "broken", "last"))
    segments = tuple(segment for segment in dataset_segments(dataset) if segment.scenario_id != "broken")
    records = (
        SelectionRecord("first", "selected"),
        SelectionRecord("broken", "no_segments", ("No candidate",)),
        SelectionRecord("last", "selected"),
    )
    path = tmp_path / "segments.json"
    write_test_segments(path, dataset, segments, selections=records)
    config = configuration(PreparationAttack(assets="source"), dataset=dataset, segments=load_segments(path))
    prepared = Experiment.prepare(config)
    assert prepared.segments == segments
    assert prepared.artifacts["probe"] == {"asset": "source", "origins": [
        ("first", 0, 2), ("first", 2, 4), ("last", 0, 2), ("last", 2, 4),
    ]}
    assert prepared.selections == records


def test_prepare_uses_existing_artifacts_on_resume(tmp_path):
    class ImportedAttack(MinimalAttack):
        def run_offline(self, context):
            raise AssertionError("Imported artifacts should skip the offline phase")

    class DeferredAttack(MinimalAttack):
        def __init__(self, ready):
            super().__init__()
            self.ready = ready

        def run_offline(self, context):
            if not self.ready.exists():
                raise RuntimeError("Offline inputs are unavailable")
            return "generated"

    source = tmp_path / "provided"
    output = tmp_path / "prepared"
    ready = tmp_path / "ready"
    imported = ImportedAttack()
    imported.save_artifacts({"texture": "provided"}, source)
    config = replace(
        configuration(imported, output=output),
        attacks={"probe": imported, "second": DeferredAttack(ready)}, artifacts={"probe": source},
    )
    with pytest.raises(RuntimeError, match="Offline inputs are unavailable"):
        Experiment.prepare(config)
    source.rename(tmp_path / "moved-source")
    ready.touch()
    prepared = Experiment.prepare(config, resume=True)
    assert prepared.artifacts == {"probe": {"texture": "provided"}, "second": "generated"}
    assert prepared.offline_reports["probe"].values["artifact_source"].value == str(source)
    restored = PreparedExperiment.load(config, output)
    assert restored.artifacts == prepared.artifacts
    assert restored.offline_reports["probe"].values == prepared.offline_reports["probe"].values

    imported.save_artifacts({"texture": "replaced"}, source)
    with pytest.raises(ConfigurationMismatchError, match="artifacts.probe changed since preparation"):
        Experiment.prepare(config, resume=True)
    with pytest.raises(ConfigurationMismatchError, match="imported artifacts for other attacks"):
        Experiment.prepare(replace(config, artifacts={}), resume=True)


def test_validate_artifact_directories_without_starting_services(tmp_path):
    config = configuration(MinimalAttack())
    missing = tmp_path / "missing"
    with pytest.raises(ValueError, match="artifacts references unknown attacks: other"):
        replace(config, artifacts={"other": missing})
    with pytest.raises(ValueError, match=r"artifacts.probe must be an existing directory: .*missing"):
        Experiment.validate(replace(config, artifacts={"probe": missing}))
    missing.touch()
    with pytest.raises(ValueError, match=r"artifacts.probe must be an existing directory: .*missing"):
        Experiment.validate(replace(config, artifacts={"probe": missing}))


def test_prepared_origin_references(tmp_path, monkeypatch, carla_dataset):
    CarlaNativeBoundary().install(monkeypatch, None)
    recipe = carla_dataset.native("scene")
    ego = {**recipe.scenario["ego"],
           "blueprint_attributes": {"role_name": "hero", "ros2_ackermann_control": True}}
    scenario = {**recipe.scenario, "ego": ego}
    dataset = CarlaDataset({"scene": replace(recipe, scenario=scenario)})
    simulator = CarlaSimulator({"rate": 10}, ground_settle_s=0., camera_warmup_s=0.,
                               ego_control="ros2", realtime_factor=1000.)
    output = tmp_path / "prepared"
    config = ExperimentConfiguration(
        dataset, simulator, DrivingAdapter(lambda seed: ExternalAVStack()),
        {"probe": MinimalAttack()}, segments=dataset_segments(dataset, max_segments=1),
        runs=RunsConfiguration(
            treatments=(TreatmentConfiguration("clean"),), strict=True, output=output))
    Experiment.prepare(config)

    # An added execution seed can reuse the offline artifacts.
    expanded = replace(config, runs=replace(config.runs, seeds=(0, 17)))
    Experiment.prepare(expanded, resume=True)
    execution = replace(expanded, runs=replace(expanded.runs, output=None))
    result = Experiment.execute(PreparedExperiment.load(execution, output))
    assert [(run.seed, run.log.status) for run in result.runs] == [(0, "completed"), (17, "completed")]

    CarlaNativeBoundary(external_ego_throttle=.5).install(monkeypatch, None)
    with pytest.raises(RuntimeError, match="External controls before the CARLA run changed"):
        Experiment.execute(PreparedExperiment.load(execution, output))
    CarlaNativeBoundary().install(monkeypatch, None)

    moved_ego = {**ego, "spawn": 1}
    changed = replace(config, dataset=CarlaDataset({"scene": replace(
        recipe, scenario={**scenario, "ego": moved_ego})}),
        runs=replace(config.runs, output=None))
    with pytest.raises(ValueError, match="No matching prepared origin reference.*seed 0"):
        Experiment.execute(PreparedExperiment.load(changed, output))


def test_execute(tmp_path):
    received_maps = []

    class MapAwareAttack(MinimalAttack):
        def create_runtime(self, segment, artifacts, scenario_map):
            received_maps.append(scenario_map)
            return super().create_runtime(segment, artifacts, scenario_map)

    marker = tmp_path / "stopped.jsonl"
    scenario_map = ScenarioMap(road_boundaries=(np.array([[0., 0., 0.], [1., 0., 0.]]),))
    config = configuration(
        MapAwareAttack(stop_marker_path=marker), dataset=MemoryDataset(maps={"scene": scenario_map}),
        seeds=(2, 7), treatments=(
            TreatmentConfiguration("clean"), TreatmentConfiguration("attacked", "probe"),
            TreatmentConfiguration("failed", environment={"world": {"fail": True}}),
        ),
    )
    prepared = Experiment.prepare(config)
    result = Experiment.execute(prepared)
    assert isinstance(result.scenario_maps["scene"], ScenarioMap)
    expected = {(index, seed, treatment) for index in (0, 1) for seed in (2, 7)
                for treatment in ("clean", "attacked", "failed")}
    assert {(run.segment_index, run.seed, run.treatment) for run in result.runs} == expected
    assert {run.treatment for run in result.failures} == {"failed"}
    assert len(received_maps) == 4
    for received in received_maps:
        np.testing.assert_array_equal(received.road_boundaries, scenario_map.road_boundaries)
    for run in result.runs:
        if run.treatment == "failed":
            assert run.log.status == "failed" and "RuntimeError" in run.error
            continue
        assert run.log.status == "completed"
        assert run.log.steps[0].physical_pre.frame == run.segment.start.position
        if run.treatment == "attacked":
            progress = [output.value["decision"] for step in run.log.steps
                        for output in step.outputs if output.name == "progress"]
            assert progress == [0, 1]
    assert marker.read_text().strip()
    with pytest.raises(RuntimeError, match="memory simulation failed"):
        Experiment.execute(Experiment.prepare(replace(config, runs=replace(config.runs, strict=True))))

    # A later attack instance is constructed before the first treatment starts. Interruption
    # must propagate and release that pending participant even though its setup never ran.
    interrupted_marker = tmp_path / "pending-stopped.jsonl"
    interrupted = configuration(MinimalAttack(stop_marker_path=interrupted_marker), treatments=(
        TreatmentConfiguration("interrupted", environment={"world": {"interrupt": True}}),
        TreatmentConfiguration("pending", "probe"),
    ))
    with pytest.raises(KeyboardInterrupt):
        Experiment.execute(Experiment.prepare(interrupted))
    stopped = [json.loads(line) for line in interrupted_marker.read_text().splitlines()]
    assert {"scenario": "scene", "start": 0} in stopped


def test_multiple_attacks(tmp_path):
    dataset = MemoryDataset()
    config = ExperimentConfiguration(
        dataset, MemorySimulator(), DrivingAdapter(lambda seed: ConstantAVStack()),
        {"green": MinimalAttack(), "blue": MinimalAttack()},
        segments=dataset_segments(dataset, max_segments=1),
        runs=RunsConfiguration(treatments=(
            TreatmentConfiguration("clean"), TreatmentConfiguration("green", "green"),
            TreatmentConfiguration("blue", "blue"),
            TreatmentConfiguration("green_rain", "green", environment={"world": {"weather": "rain"}}),
        ), output=tmp_path / "results"),
    )
    result = Experiment.execute(Experiment.prepare(config))
    assert {(run.attack_name, run.treatment) for run in result.runs} == {
        (None, "clean"), ("green", "green"), ("green", "green_rain"), ("blue", "blue"),
    }
    assert all(run.log.status == "completed" for run in result.runs)
    assert set(result.groups) == {(0, 0, 0)}
    assert all(run.repeat == 0 and "repeat" not in run.log.metadata for run in result.runs)
    clean_directories = list((tmp_path / "results" / "runs").glob("segment-*/seed-*/clean"))
    assert clean_directories == [tmp_path / "results" / "runs" / "segment-00000" / "seed-0" / "clean"]
    saved = ExperimentResult.load(config.runs.output, config)
    logs = {run.treatment: run.log for run in saved.runs}
    for run in result.runs:
        assert len(run.log.steps) == 2 and run.log.events and run.log.captures
        np.testing.assert_equal(asdict(run.log), asdict(logs[run.treatment]))
    report = evaluate(result, config)
    assert not report.metric_errors
    assert report.as_dict() == evaluate(saved, config).as_dict()


def test_run_parts(tmp_path):
    class CohortAttack(MinimalAttack):
        def run_offline(self, context):
            return {"train": context.segments, "validation": context.validation_segments}

    parts = ("train", "validation", "test")
    dataset = MemoryDataset(scenario_ids=parts)
    segments = tuple(
        replace(segment, part=segment.scenario_id) for segment in dataset_segments(dataset, max_segments=1)
    )
    config = configuration(
        CohortAttack(), dataset=dataset, segments=segments, output=tmp_path / "runs",
    )
    prepared = Experiment.prepare(config)
    assert prepared.segments == segments
    assert prepared.artifacts == {"probe": {"train": segments[:1], "validation": segments[1:2]}}
    result = Experiment.execute(prepared)
    assert {run.part for run in result.runs} == {"test"}
    assert {run.segment_index for run in result.runs} == {2}
    assert all(run.log.metadata["segment"]["part"] == "test" for run in result.runs)

    train_config = replace(config, runs=replace(config.runs, parts=("train",), output=tmp_path / "train"))
    training = PreparedExperiment.load(train_config, config.runs.output)
    assert {run.part for run in Experiment.execute(training).runs} == {"train"}


def test_shared_deployment_budget():
    class BudgetAttack(MinimalAttack):
        def run_offline(self, context):
            return context.deployment.ticks

    class SlowDeploymentAttack(BudgetAttack):
        def deployment_ticks(self, segment):
            return 3

    dataset = MemoryDataset()
    first, too_early, last = dataset_segments(dataset, max_segments=3)
    config = ExperimentConfiguration(
        dataset, MemorySimulator(), DrivingAdapter(lambda seed: ConstantAVStack()),
        {"fast": BudgetAttack(), "slow": SlowDeploymentAttack()},
        segments=(first, last),
    )
    prepared = Experiment.prepare(config)
    assert prepared.artifacts == {"fast": 3, "slow": 3}
    assert prepared.segments == (first, last)
    with pytest.raises(ValueError, match="Segment 1.*shared deployment budget 3"):
        Experiment.prepare(replace(config, segments=(first, too_early, last)))


def test_prepare_resume(tmp_path):
    class CheckpointAttack(MinimalAttack):
        def __init__(self, marker_path, ready_path=None, artifact_value="prepared"):
            super().__init__()
            self.marker_path, self.ready_path = marker_path, ready_path
            self.artifact_value = artifact_value

        def run_offline(self, context):
            if self.ready_path is not None and not self.ready_path.exists():
                raise RuntimeError("offline dependency unavailable")
            with self.marker_path.open("x") as stream:
                stream.write("prepared")
            return self.artifact_value

    empty_marker, first_marker, second_marker, ready = (
        tmp_path / name for name in ("empty", "first", "second", "ready"))
    dataset = MemoryDataset()
    config = ExperimentConfiguration(
        dataset, MemorySimulator(), DrivingAdapter(lambda seed: ConstantAVStack()),
        {"empty": CheckpointAttack(empty_marker, artifact_value=None),
         "first": CheckpointAttack(first_marker), "second": CheckpointAttack(second_marker, ready)},
        segments=dataset_segments(dataset, max_segments=1),
        runs=RunsConfiguration(output=tmp_path / "prepare", strict=True),
    )
    with pytest.raises(RuntimeError, match="offline dependency unavailable"):
        Experiment.prepare(config)
    output = tmp_path / "prepare"
    assert not (output / "prepared.json").exists()
    assert (output / "preparation-progress.json").is_file()
    progress_path = output / "preparation-progress.json"
    progress = json.loads(progress_path.read_text())
    assert progress["completed_attacks"] == ["empty", "first"]
    assert progress["attacks_with_artifacts"] == ["first"]
    assert not (output / "attacks/empty/artifacts").exists()
    assert progress["segments"] == [encode_segment(segment) for segment in config.scenario_segments]
    first_saved = first_marker.read_bytes()
    with pytest.raises(ConfigurationMismatchError, match="seed"):
        Experiment.prepare(replace(config, runs=replace(config.runs, seeds=(1,))), resume=True)
    with pytest.raises(RuntimeError, match="offline dependency unavailable"):
        Experiment.prepare(config, resume=True)
    assert not (output / "attacks/empty/artifacts").exists()
    ready.touch()
    prepared = Experiment.prepare(config, resume=True)
    assert first_marker.read_bytes() == first_saved
    assert prepared.artifacts == {"empty": None, "first": "prepared", "second": "prepared"}
    assert (output / "prepared.json").is_file()
    assert json.loads((output / "prepared.json").read_text())["attacks_with_artifacts"] == [
        "first", "second",
    ]
    # A complete checkpoint also loads directly without repeating either offline phase.
    assert Experiment.prepare(config, resume=True).artifacts == prepared.artifacts
    with pytest.raises(ValueError, match="exist"):
        Experiment.prepare(config)

    retained_output = tmp_path / "retained"
    retained_output.mkdir()
    retained_report = retained_output / "offline_report.html"
    retained_report.write_text("previous report")
    retained_config = configuration(MinimalAttack(), output=retained_output)
    with pytest.raises(ValueError, match="already exists"):
        Experiment.prepare(retained_config)
    assert retained_report.read_text() == "previous report"
    retained_report.unlink()
    (retained_output / "attacks").mkdir()
    with pytest.raises(ValueError, match="already exists"):
        Experiment.prepare(retained_config)


def test_execute_resume(tmp_path):
    config = configuration(MinimalAttack(), max_segments=1, output=tmp_path / "resume", treatments=(
        TreatmentConfiguration("clean"),
        TreatmentConfiguration("failed", environment={"world": {"fail": True}}),
        TreatmentConfiguration("interrupted", environment={"world": {"interrupt": True}}),
        TreatmentConfiguration("pending", "probe"),
    ))
    prepared = Experiment.prepare(config)
    with pytest.raises(KeyboardInterrupt):
        Experiment.execute(prepared)
    base = tmp_path / "resume" / "runs" / "segment-00000" / "seed-0"
    clean_manifest = base / "clean" / "manifest.json"
    saved_clean = clean_manifest.read_bytes()
    retained_file = base / "clean" / "retained.txt"
    retained_file.write_text("preserve completed directory")
    assert json.loads((base / "failed" / "manifest.json").read_text())["status"] == "failed"
    # Recover the fake external world's faults before resuming the same requested run identities.
    recovered_config = replace(config, runs=replace(
        config.runs, treatments=tuple(replace(treatment, environment={})
                                    for treatment in config.runs.treatments)))
    recovered = replace(prepared, configuration=recovered_config)
    completed = Experiment.execute(recovered, resume=True)
    assert len(completed.runs) == 4
    assert all(run.log.status == "completed" for run in completed.runs)
    assert clean_manifest.read_bytes() == saved_clean
    assert retained_file.read_text() == "preserve completed directory"
    assert {run.treatment for run in completed.runs} == {"clean", "failed", "interrupted", "pending"}
    all_manifests = {path: path.read_bytes() for path in base.glob("*/manifest.json")}
    assert all_manifests
    resumed = Experiment.execute(recovered, resume=True)
    for run in resumed.runs:
        assert len(run.log.steps) == 2 and run.log.events and run.log.captures
    assert {path: path.read_bytes() for path in base.glob("*/manifest.json")} == all_manifests
    assert retained_file.read_text() == "preserve completed directory"


def test_repeated_runs(tmp_path):
    starts = []

    def record_start(value, context):
        starts.append(context.simulator_runtime.native["world"]["weather"])
        if len(starts) == 3:
            raise KeyboardInterrupt
        return value

    output = tmp_path / "repeat-runs"
    default = replace(configuration(MinimalAttack(), max_segments=1, output=output, treatments=(
        TreatmentConfiguration("clean", environment={"world": {"weather": "clear"}}),
        TreatmentConfiguration("attacked", "probe", environment={"world": {"weather": "rain"}}),
    )), simulator=MemorySimulator(can_repeat_runs=True), hooks=HookSet((Hook("simulator.setup", record_start),)))
    Experiment.prepare(default)
    preparation = (output / "prepared.json").read_bytes()
    config = replace(default, runs=replace(default.runs, repeats=2))
    prepared = PreparedExperiment.load(config, output)
    with pytest.raises(KeyboardInterrupt):
        Experiment.execute(prepared)
    assert starts == ["clear", "rain", "clear"]
    root = output / "runs" / "segment-00000" / "seed-0"
    completed = {path: path.read_bytes() for path in root.glob("repeat-0/*/manifest.json")}
    assert set(completed) == {root / "repeat-0" / name / "manifest.json"
                              for name in ("clean", "attacked")}

    result = Experiment.execute(prepared, resume=True)
    assert [(run.repeat, run.treatment) for run in result.runs] == [
        (0, "clean"), (0, "attacked"), (1, "clean"), (1, "attacked"),
    ]
    assert starts == ["clear", "rain", "clear", "clear", "rain"]
    assert (output / "prepared.json").read_bytes() == preparation
    assert all(path.read_bytes() == prior for path, prior in completed.items())
    assert set(result.groups) == {(0, 0, 0), (0, 0, 1)}
    for run in result.runs:
        assert run.log.status == "completed"
        assert run.log.path == root / f"repeat-{run.repeat}" / run.treatment
        assert run.log.metadata["repeat"] == run.repeat
        assert run.log.metadata["seed"] == run.seed == 0
        if run.treatment == "attacked":
            assert [out.value["decision"] for step in run.log.steps for out in step.outputs
                    if out.name == "progress"] == [0, 1]

    extra = root / "repeat-2" / "clean"
    copytree(root / "repeat-1" / "clean", extra)
    invalid_name = root / "repeat-01" / "clean"
    copytree(root / "repeat-1" / "clean", invalid_name)
    loaded = ExperimentResult.load(output, config)
    assert [(run.group, run.treatment) for run in loaded.runs] == [
        (run.group, run.treatment) for run in result.runs
    ]
    assert loaded.notices == (
        f"Skipping saved run with invalid directory name: {invalid_name}",
        f"Skipping saved run that the saved preparation does not expect: {extra}",
    )
    assert not loaded.failures


def test_execute_resume_revalidates_run_settings(tmp_path):
    config = configuration(MinimalAttack(), max_segments=1, output=tmp_path / "resume", treatments=(
        TreatmentConfiguration("clean"), TreatmentConfiguration("pending", "probe")))
    prepared = Experiment.prepare(config)
    Experiment.execute(prepared)
    base = config.runs.output / "runs" / "segment-00000" / "seed-0"
    retained_file = base / "clean" / "retained.txt"
    retained_file.write_text("preserve completed directory")
    all_manifests = {path: path.read_bytes() for path in base.glob("*/manifest.json")}
    # A completed manifest with another treatment's attack identity must be replaced.
    pending_manifest = base / "pending" / "manifest.json"
    mismatched = json.loads(pending_manifest.read_text())
    mismatched["metadata"]["attack_name"] = "other"
    pending_manifest.write_text(json.dumps(mismatched))
    replaced_file = base / "pending" / "replaced.txt"
    replaced_file.write_text("discard mismatched run directory")
    repaired = Experiment.execute(prepared, resume=True)
    assert all(run.log.status == "completed" for run in repaired.runs)
    pending = next(run for run in repaired.runs if run.treatment == "pending")
    assert pending.log.metadata["attack_name"] == pending.attack_name == "probe"
    assert not replaced_file.exists()
    assert {path: path.read_bytes() for path in all_manifests if path != pending_manifest} == {
        path: content for path, content in all_manifests.items() if path != pending_manifest
    }
    assert retained_file.read_text() == "preserve completed directory"

    # Execution settings form part of the checkpoint identity, not just the run's location.
    shorter = replace(prepared, configuration=replace(
        config, runs=replace(config.runs, decision_steps=1),
    ))
    shortened = Experiment.execute(shorter, resume=True)
    assert all(run.log.status == "completed" and len(run.log.steps) == 1 for run in shortened.runs)
    assert all(run.log.metadata["decision_steps"] == 1 for run in shortened.runs)
    assert all(run.log.metadata["selected_decision_steps"] == 2 for run in shortened.runs)
    assert not retained_file.exists()
    short_manifests = {path: path.read_bytes() for path in base.glob("*/manifest.json")}
    retained_file.write_text("retain unchanged shorter execution")
    Experiment.execute(shorter, resume=True)
    assert {path: path.read_bytes() for path in short_manifests} == short_manifests
    assert retained_file.read_text() == "retain unchanged shorter execution"

    changed = replace(shorter, configuration=replace(
        shorter.configuration, runs=replace(
            shorter.configuration.runs,
            treatments=tuple(replace(t, environment={"world": {"weather": "rain"}})
                             if t.name == "pending" else t for t in shorter.configuration.runs.treatments),
        ),
    ))
    replaced_file.write_text("discard changed treatment environment")
    changed_runs = Experiment.execute(changed, resume=True)
    pending = next(run for run in changed_runs.runs if run.treatment == "pending")
    assert pending.log.metadata["environment"]["world"]["weather"] == "rain"
    assert not replaced_file.exists()
    assert retained_file.read_text() == "retain unchanged shorter execution"
    assert {path: path.read_bytes() for path in short_manifests if path != pending_manifest} == {
        path: content for path, content in short_manifests.items() if path != pending_manifest
    }


def test_offline_reports(tmp_path):
    class ReportingAttack(MinimalAttack):
        def __init__(self, ready_path):
            super().__init__()
            self.ready_path = ready_path

        def run_offline(self, context):
            context.report.set_value("training_segments", len(context.segments))
            context.report.set_table("samples", [{"frame": context.segments[0].start.position}])
            evidence = context.report.directory / "evidence.txt"
            evidence.write_text("completed" if self.ready_path.exists() else "partial")
            if not self.ready_path.exists():
                raise KeyboardInterrupt("offline interrupted")
            return "prepared"

    ready = tmp_path / "ready"
    output = tmp_path / "output"
    config = configuration(ReportingAttack(ready), max_segments=1, output=output)
    with pytest.raises(KeyboardInterrupt, match="offline interrupted"):
        Experiment.prepare(config)
    failed = output / "attacks" / "probe" / "offline_report"
    assert json.loads((failed / "report.json").read_text())["status"] == "failed"
    assert (failed / "files" / "evidence.txt").read_text() == "partial"
    assert (output / "offline_report.html").is_file()
    ready.touch()
    prepared = Experiment.prepare(config, resume=True)
    assert prepared.offline_reports["probe"].status == "completed"
    archives = tuple((output / "attacks" / "probe" / "incomplete_offline_reports").iterdir())
    assert len(archives) == 1
    assert json.loads((archives[0] / "report.json").read_text())["status"] == "failed"
    assert (archives[0] / "files" / "evidence.txt").read_text() == "partial"
    loaded = PreparedExperiment.load(config, output)
    assert loaded.offline_reports["probe"].values["training_segments"].value == 1
    assert loaded.offline_reports["probe"].directory == failed / "files"
    assert (loaded.offline_reports["probe"].directory / "evidence.txt").read_text() == "completed"
    copied = tmp_path / "copied"
    loaded.save(copied)
    restored = PreparedExperiment.load(config, copied)
    assert restored.offline_reports["probe"].values == loaded.offline_reports["probe"].values
    assert (copied / "attacks" / "probe" / "offline_report" / "files" / "evidence.txt").read_text() == "completed"
    assert (copied / "offline_report.html").is_file()

    class UnpersistableAttack(MinimalAttack):
        def run_offline(self, context):
            # A filesystem boundary failure must not replace the offline exception.
            (context.report.directory.parent / "report.json").mkdir()
            raise RuntimeError("original offline failure")

    blocked_config = configuration(UnpersistableAttack(), max_segments=1, output=tmp_path / "blocked")
    with pytest.raises(RuntimeError, match="original offline failure") as caught:
        Experiment.prepare(blocked_config)
    assert any("Failed to save the partial offline report" in note
               for note in caught.value.__notes__)


def test_prepare_from_segment_file(tmp_path):
    config = configuration(MinimalAttack(), max_segments=1, output=tmp_path / "results")
    path = tmp_path / "segments.json"
    write_test_segments(path, config.dataset, config.scenario_segments)
    source = load_segments(path)
    config = replace(config, segments=source)
    prepared = Experiment.prepare(config)
    Experiment.execute(prepared)
    payload = path.read_bytes()
    manifest = json.loads((config.runs.output / "prepared.json").read_text())
    assert manifest["segments_source"] == {
        "path": str(path.resolve()), "sha256": hashlib.sha256(payload).hexdigest(),
    }
    assert manifest["segments"] == [encode_segment(segment) for segment in source.segments]
    assert manifest["selections"] == [{"scenario_id": "scene", "status": "selected", "reasons": []}]

    relocated = tmp_path / "relocated.json"
    path.rename(relocated)
    moved = replace(config, segments=load_segments(relocated))
    restored = PreparedExperiment.load(moved, config.runs.output)
    assert restored.segments_source == prepared.segments_source
    assert Experiment.prepare(moved, resume=True).segments == source.segments
    without_source = replace(moved, segments=source.segments)
    with pytest.raises(ConfigurationMismatchError, match="segments source"):
        ExperimentResult.load(config.runs.output, without_source)

    # The saved output can be evaluated after the source file is moved.
    relocated.unlink()
    restored.save(tmp_path / "copied-preparation")
    saved_result = ExperimentResult.load(config.runs.output, moved)
    report = evaluate(saved_result, moved)
    assert report.groups and not report.metric_errors

    relocated.write_bytes(payload + b"\n")
    with pytest.raises(ConfigurationMismatchError, match="Segments file.*changed"):
        Experiment.prepare(moved, resume=True)


def test_validate_environments():
    attack = MinimalAttack()
    attack.environment = {"world": {"lighting": {"intensity": .5}}}
    config = configuration(attack, environment={"world": {"weather": "rain"}}, treatments=(
        TreatmentConfiguration("clean"),
        TreatmentConfiguration("attacked", "probe", {"world": {"weather": "clear"}})))
    assert Experiment.validate(config) is None
    invalid_treatment = replace(config, runs=replace(config.runs, treatments=(
        TreatmentConfiguration("invalid", "probe", {"world": {"unsupported_setting": True}}),)))
    with pytest.raises(ValueError, match="does not support"):
        Experiment.validate(invalid_treatment)
    attack.environment = []
    with pytest.raises(TypeError, match="environment must be a mapping"):
        Experiment.validate(config)
