"""Saved preparations and recorded results survive the public output-directory boundary."""

from dataclasses import asdict, replace
import json

import pytest
import numpy as np

from avsectester.closed_loop.avstacks.driving_adapter import DrivingAdapter
from avsectester.closed_loop.timing import HistoryRequirement, TimingConfiguration
from avsectester.execution.runner import RecordingPolicy
from avsectester.experiment import (
    ConfigurationMismatchError, Experiment, ExperimentConfiguration, ExperimentResult,
    PreparedExperiment, RunsConfiguration, TreatmentConfiguration, load_configuration,
)
from avsectester.data_types import Unavailable
from avsectester.maps import Lane, ScenarioMap, StopLine, TrafficControl
from avsectester.runlog import RunLog
from tests.fakes import ConstantAVStack, MemoryDataset, MemorySimulator, MinimalAttack, dataset_segments


def configuration(*, dataset=None, **options):
    dataset = dataset or MemoryDataset()
    return ExperimentConfiguration(
        dataset, MemorySimulator(), DrivingAdapter(lambda seed: ConstantAVStack()),
        {"probe": MinimalAttack(assets={"value": 3})},
        segments=dataset_segments(dataset), runs=RunsConfiguration(**options),
    )


def measurements(result):
    return [(run.group, run.treatment, run.log.status,
             [(step.step, step.physical_pre.t, step.physical_post.t, step.executed_command)
              for step in run.log.steps]) for run in result.runs]


def test_prepared_experiment_save_and_load(tmp_path):
    config = configuration()
    prepared = Experiment.prepare(config)
    destination = prepared.save(tmp_path / "prepared")
    loaded = PreparedExperiment.load(config, destination)
    manifest = json.loads((destination / "prepared.json").read_text())
    assert manifest["attacks_with_artifacts"] == ["probe"]
    saved_preparation = manifest["preparation"]
    assert loaded.preparation == saved_preparation == prepared.preparation
    assert loaded.artifacts == prepared.artifacts
    assert loaded.segments == prepared.segments
    assert loaded.deployment == prepared.deployment
    assert measurements(Experiment.execute(loaded)) == measurements(Experiment.execute(prepared))
    execution_config = replace(config, runs=replace(
        config.runs, seeds=(0, 5), decision_steps=1, strict=True,
        recording=RecordingPolicy(every_n_captures=2), output=tmp_path / "execution",
        treatments=(TreatmentConfiguration("rain", "probe", {"world": {"weather": "rain"}}),),
    ))
    reused = PreparedExperiment.load(execution_config, destination)
    assert reused.preparation == saved_preparation
    resaved = reused.save(tmp_path / "resaved")
    assert (resaved / "prepared.json").read_bytes() == (destination / "prepared.json").read_bytes()

    artifact_config = replace(config, attacks={
        "empty": MinimalAttack(), "zeta": MinimalAttack(assets={"value": 3}),
        "alpha": MinimalAttack(assets=0),
    }, runs=replace(config.runs, treatments=()))
    artifact_prepared = Experiment.prepare(artifact_config)
    artifact_output = artifact_prepared.save(tmp_path / "artifacts")
    assert not (artifact_output / "attacks/empty/artifacts").exists()
    artifact_manifest = artifact_output / "prepared.json"
    assert json.loads(artifact_manifest.read_text())["attacks_with_artifacts"] == ["zeta", "alpha"]
    assert PreparedExperiment.load(artifact_config, artifact_output).artifacts == {
        "empty": None, "zeta": {"value": 3}, "alpha": 0,
    }
    # Unlisted files remain untouched and cannot restore a stale artifact.
    empty = artifact_config.attacks["empty"]
    empty_directory = artifact_output / "attacks/empty/artifacts"
    empty.save_artifacts("stale", empty_directory)
    stale = (empty_directory / "artifacts.pkl").read_bytes()
    artifact_prepared.save(artifact_output)
    assert (empty_directory / "artifacts.pkl").read_bytes() == stale
    assert PreparedExperiment.load(artifact_config, artifact_output).artifacts["empty"] is None
    specification = {
        "dataset": config.dataset, "simulator": config.simulator, "avstack": config.avstack,
        "segments": config.scenario_segments,
        "attacks": {"probe": {"type": "tests.fakes:MinimalAttack", "options": {
            "assets": 1, "stop_marker_path": "marker",
        }}},
    }
    ordered = Experiment.prepare(load_configuration(specification)).save(tmp_path / "ordered")
    specification["attacks"]["probe"]["options"] = {"stop_marker_path": "marker", "assets": 1}
    reordered = PreparedExperiment.load(load_configuration(specification), ordered)
    reordered.save(tmp_path / "reordered")
    assert (tmp_path / "reordered/prepared.json").read_bytes() == (ordered / "prepared.json").read_bytes()
    for assets in (True, 1.0):
        specification["attacks"]["probe"]["options"]["assets"] = assets
        with pytest.raises(ConfigurationMismatchError, match="configuration differs"):
            PreparedExperiment.load(load_configuration(specification), ordered)

    changed = replace(config, attacks={"probe": MinimalAttack(assets={"value": 4})})
    with pytest.raises(ConfigurationMismatchError, match="configuration differs"):
        PreparedExperiment.load(changed, destination)
    different_seed = replace(config, runs=replace(config.runs, seeds=(3,)))
    with pytest.raises(ConfigurationMismatchError, match=r"preparation.seed: old=0, new=3"):
        PreparedExperiment.load(different_seed, destination)
    different_timing = replace(config, runs=replace(config.runs,
        timing=TimingConfiguration(planner_delay_us=100000)))
    with pytest.raises(ConfigurationMismatchError, match="timing"):
        PreparedExperiment.load(different_timing, destination)
    different_history = replace(config, avstack=DrivingAdapter(config.avstack.factory,
        history=HistoryRequirement(samples=3)))
    with pytest.raises(ConfigurationMismatchError, match="history"):
        PreparedExperiment.load(different_history, destination)
    different_environment = replace(
        config, runs=replace(config.runs, environment={"world": {"weather": "rain"}}),
    )
    with pytest.raises(ConfigurationMismatchError, match=r"offline_environments.probe: old=.*new=.*rain"):
        PreparedExperiment.load(different_environment, destination)

    dataset = MemoryDataset(decision_steps=10)
    late = replace(configuration(dataset=dataset), segments=dataset_segments(dataset, max_segments=4)[3:])
    late_output = Experiment.prepare(late).save(tmp_path / "late")
    changed_timeline = replace(late, dataset=MemoryDataset(decision_steps=4))
    with pytest.raises(ValueError, match=r"Segment 0 \(scene, 6–8\).*outside"):
        PreparedExperiment.load(changed_timeline, late_output)


def test_experiment_result_load(tmp_path):
    centerline = np.array([[0., 0., 0.], [5., 0., 0.]])
    scenario_map = ScenarioMap(
        lanes={"lane": Lane("lane", centerline, centerline + [0., 1., 0.],
                            centerline - [0., 1., 0.], "driving")},
        traffic_controls={"stop": TrafficControl("stop", "stop_sign", "STOP", np.eye(4),
                                                (.1, 1., 1.), "face_center", ("lane",), "line")},
        stop_lines={"line": StopLine("line", np.array([[2., -1., 0.], [2., 1., 0.]]),
                                     "STOP", "stop_sign", ("lane",), "stop")},
    )
    config = configuration(output=tmp_path / "experiment", recording=RecordingPolicy(sensor_ids=("front",)),
                           dataset=MemoryDataset(scenario_ids=("scene", "unmapped"), maps={"scene": scenario_map}))
    prepared = Experiment.prepare(config)
    original = Experiment.execute(prepared)
    loaded = ExperimentResult.load(config.runs.output, config)
    for run, restored in zip(original.runs, loaded.runs, strict=True):
        assert len(run.log.steps) == 2 and run.log.events and run.log.captures
        np.testing.assert_equal(asdict(run.log), asdict(restored.log))
    # Saved sensor payloads stay on disk. Results keep every other recorded field.
    for result in (original, loaded):
        assert all(step.model_observation.sensor_data == {}
                   for run in result.runs for step in run.log.steps)
    assert "front" in RunLog.read(original.runs[0].log.path).steps[0].model_observation.sensor_data
    analysis_config = replace(config, runs=replace(config.runs, environment={"world": {"weather": "rain"}}))
    assert measurements(ExperimentResult.load(config.runs.output, analysis_config)) == measurements(original)
    assert (config.runs.output / "maps/scene.json").is_file()
    assert (config.runs.output / "maps/unmapped.json").is_file()
    np.testing.assert_array_equal(loaded.scenario_maps["scene"].lanes["lane"].centerline, centerline)
    assert loaded.scenario_maps["scene"].traffic_controls["stop"].stop_line_id == "line"
    assert loaded.scenario_maps["scene"].stop_lines["line"].control_id == "stop"
    offline_config = replace(config, dataset=MemoryDataset(scenario_ids=(), scenarios_error="offline"))
    offline = ExperimentResult.load(config.runs.output, offline_config)
    assert measurements(offline) == measurements(original)
    assert isinstance(loaded.scenario_maps["unmapped"], Unavailable)
    assert loaded.scenario_maps["unmapped"].reason == original.scenario_maps["unmapped"].reason
    clean_only = replace(config, runs=replace(
        config.runs, treatments=(TreatmentConfiguration("clean"),)))
    filtered = ExperimentResult.load(config.runs.output, clean_only)
    assert len(filtered.notices) == 4
    assert all("Skipping saved run for removed treatment" in note for note in filtered.notices)
    assert {run.treatment for run in filtered.runs} == {"clean"}
    failed = original.runs[0]
    assert failed.log.path is not None
    manifest = failed.log.path / "manifest.json"
    manifest.write_text("{incomplete JSON")
    loaded = ExperimentResult.load(config.runs.output, config)
    assert len(loaded.runs) == len(original.runs)
    assert [(run.group, run.treatment) for run in loaded.failures] == [(failed.group, failed.treatment)]
    assert "Run read failed" in loaded.failures[0].error
    assert all(run.log.status == "completed" for run in loaded.runs[1:])

    manifest.unlink()
    incomplete = ExperimentResult.load(config.runs.output, config)
    assert incomplete.failures[0].log.status == "incomplete"
    assert "no saved manifest" in incomplete.failures[0].error
    changed = replace(config, attacks={"probe": MinimalAttack(assets={"value": 4})})
    with pytest.raises(ConfigurationMismatchError, match="configuration differs"):
        ExperimentResult.load(config.runs.output, changed)
    path = config.runs.output / "prepared.json"
    saved = json.loads(path.read_text())
    saved["segments"][0]["stop"]["timestamp"] += .1
    path.write_text(json.dumps(saved))
    with pytest.raises(ConfigurationMismatchError, match="Saved segments differ"):
        ExperimentResult.load(config.runs.output, config)
