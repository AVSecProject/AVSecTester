"""Experiments organize saved runs and select evaluation defaults without dataset reads."""

from dataclasses import asdict, replace

import numpy as np

from avsectester.closed_loop.avstacks.driving_adapter import DrivingAdapter
from avsectester.evaluation import EvaluationConfiguration, Metric
from avsectester.evaluation.implemented.general import DrivingMetrics, TrajectoryDeviation
from avsectester.experiment import (
    ExperimentConfiguration, ExperimentResult, RunsConfiguration, TreatmentConfiguration,
    TreatmentResult, evaluate,
)
from avsectester.maps import ScenarioMap
from avsectester.runlog import RunLog
from avsectester.segments import SelectionRecord
from tests.fakes import (
    ConstantAVStack, MemoryDataset, MemorySimulator, MinimalAttack, dataset_segments,
)


class MapMetric(Metric):
    def evaluate(self, group):
        return {name: {"boundaries": len(group.scenario_map.road_boundaries)} for name in group.runs}


def test_evaluate(tmp_path, make_log):
    dataset = MemoryDataset(scenario_ids=("scene", "other"))
    segments = tuple(replace(segment, part=part) for segment, part in zip(
        dataset_segments(dataset, max_segments=1), ("train", "test"), strict=True,
    ))
    configuration = ExperimentConfiguration(
        dataset, MemorySimulator(), DrivingAdapter(lambda seed: ConstantAVStack()),
        segments=segments, attacks={"attack": MinimalAttack(), "other": MinimalAttack()},
        evaluation=EvaluationConfiguration((DrivingMetrics(), TrajectoryDeviation(), MapMetric())),
        runs=RunsConfiguration(
            treatments=(TreatmentConfiguration("clean"), TreatmentConfiguration("attacked", "attack"),
                        TreatmentConfiguration("rain", "other")), parts=("train", "test"), output=tmp_path,
        ),
    )
    runs = []
    for index in (0, 1):
        for seed in (0, 1):
            for name in ("rain", "attacked", "clean"):
                log = make_log([2., 2.], detections=None)
                runs.append(TreatmentResult(
                    {"clean": None, "attacked": "attack", "rain": "other"}[name],
                    index, segments[index], name, seed, log))
    runs[-3] = replace(runs[-3], log=RunLog(status="failed"), error="sensor disconnected")
    selections = tuple(SelectionRecord(segment.scenario_id, "selected") for segment in segments)
    result = ExperimentResult(tuple(runs), selections=selections, scenario_maps={"scene": ScenarioMap(
        road_boundaries=(np.array([[0., 1., 0.], [5., 1., 0.]]),),
    )})
    report = evaluate(result, configuration)
    assert [(group["segment_index"], group["seed"]) for group in report.groups] == [
        (0, 0), (0, 1), (1, 0), (1, 1),
    ]
    assert all(list(group["treatments"]) == ["clean", "attacked", "rain"] for group in report.groups)
    assert report.groups[-1]["treatments"]["rain"]["error"] == "sensor disconnected"
    assert report.groups[0]["treatments"]["clean"]["metrics"]["MapMetric.boundaries"] == 1
    assert report.selections == [asdict(selection) for selection in selections]
    assert report.groups[0]["treatment_attacks"] == {"clean": None, "attacked": "attack", "rain": "other"}
    assert [group["part"] for group in report.groups] == ["train", "train", "test", "test"]
    assert (tmp_path / "evaluation/report.json").is_file()
    assert (tmp_path / "evaluation_report.html").is_file()
    assert report.experiment["dataset_type"] == "tests.fakes:MemoryDataset"
    assert report.experiment["scenarios_considered"] == 2
    assert report.experiment["decision_steps"] is None
    assert report.experiment["executed_parts"] == ["train", "test"]
    assert report.experiment["comparison_groups"] == 4
    assert report.experiment["treatments"][0] == {
        "treatment": "clean", "attack": None, "attack_type": None,
    }
    assert (tmp_path / "evaluation/runs.csv").is_file()
    assert {p.name for p in (tmp_path / "evaluation/plots").glob("*.png")} == {
        f"segment-{index:05d}-seed-{seed}.png" for index in (0, 1) for seed in (0, 1)
    }
    assert report.repeats == 1

    repeated_output = tmp_path / "repeated"
    repeated_configuration = replace(
        configuration, simulator=MemorySimulator(can_repeat_runs=True),
        runs=replace(configuration.runs, repeats=2, output=repeated_output),
    )
    repeated = replace(result, runs=tuple(
        replace(run, repeat=repeat) for repeat in range(2) for run in result.runs[:3]
    ))
    repeated_report = evaluate(repeated, repeated_configuration)
    assert repeated_report.repeats == 2
    assert [(group["segment_index"], group["seed"], group["repeat"])
            for group in repeated_report.groups] == [(0, 0, 0), (0, 0, 1)]
    assert {p.name for p in (repeated_output / "evaluation/plots").glob("*.png")} == {
        f"segment-00000-seed-0-repeat-{repeat}.png" for repeat in range(2)
    }
    repeated_without_output = replace(
        repeated_configuration, runs=replace(repeated_configuration.runs, output=None),
    )
    empty_report = evaluate(ExperimentResult(), repeated_without_output)
    assert empty_report.repeats == 2 and not empty_report.repeat_pairs

    default_configuration = replace(
        configuration, runs=replace(configuration.runs, output=None), evaluation=EvaluationConfiguration())
    defaults = evaluate(result, default_configuration)
    assert [metric["type"].split(":")[-1] for metric in defaults.metrics] == [
        "DrivingMetrics", "TrajectoryDeviation",
    ]
    detected = replace(result, runs=tuple(replace(run, log=replace(
        run.log, steps=[replace(step, detections=[]) for step in run.log.steps])) for run in result.runs))
    assert [metric["type"].split(":")[-1] for metric in evaluate(detected, default_configuration).metrics] == [
        "DrivingMetrics", "TrajectoryDeviation", "DetectionMetrics",
    ]
