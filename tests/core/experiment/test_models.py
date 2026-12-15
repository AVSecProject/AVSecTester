"""Preparation models define the canonical inputs used by offline work."""

from dataclasses import replace

import pytest

from avsectester.closed_loop.avstacks.driving_adapter import DrivingAdapter
from avsectester.experiment import Experiment, ExperimentConfiguration, RunsConfiguration
from tests.fakes import ConstantAVStack, MemoryDataset, MemorySimulator, MinimalAttack, dataset_segments


def test_preparation_record():
    color = (255, 200, 100)
    attack = MinimalAttack()
    attack.environment = {"world": {"lighting": {"intensity": .5}}}
    dataset = MemoryDataset()
    configuration = ExperimentConfiguration(
        dataset, MemorySimulator(), DrivingAdapter(lambda seed: ConstantAVStack()),
        {"probe": attack}, segments=dataset_segments(dataset), runs=RunsConfiguration(seeds=(3, 7), environment={"world": {
            "weather": "rain", "lighting": {"street_lights": {"color": color}},
        }}),
    )
    assert Experiment.prepare(configuration).preparation == {
        "seed": 3,
        "timing": {"decision_period_us": None, "sensors": {}, "pose_reporting_interval_us": 0,
                   "planner_delay_us": 0, "force_gt_duration_us": 0,
                   "skip_driver_during_force_gt": False},
        "history": {"duration_us": 0, "samples": 1},
        "offline_environments": {"probe": {
            "world": {"weather": "rain", "lighting": {
                "street_lights": {"color": list(color)}, "intensity": .5,
            }}, "sensors": [],
        }},
    }
    actual_color = configuration.runs.environment["world"]["lighting"]["street_lights"]["color"]
    assert actual_color == color and isinstance(actual_color, tuple)


def test_prepared_experiment_rejects_changed_segments():
    dataset = MemoryDataset(scenario_ids=("a", "b"))
    first, *remaining = dataset_segments(dataset, max_segments=1)
    config = ExperimentConfiguration(
        dataset, MemorySimulator(), DrivingAdapter(lambda seed: ConstantAVStack()),
        {"probe": MinimalAttack()}, segments=(first,),
    )
    prepared = Experiment.prepare(config)
    with pytest.raises(ValueError, match="Prepared segments differ from the configured segments"):
        replace(prepared, configuration=replace(config, segments=remaining))
