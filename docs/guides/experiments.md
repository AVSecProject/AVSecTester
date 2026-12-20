# Experiments

> **Audience:** Experiment authors.
>
> **Outcome:** Prepare artifacts, execute treatments and resume saved work.
>
> **Prerequisites:** [Architecture](../concepts/architecture.md).

## Prepare and execute attacks

`Experiment` accepts a typed configuration, mapping or YAML path. `prepare` checks the supplied
segments and obtains the configured attacks' artifacts. `execute` runs the treatment groups.
The module-level `evaluate` function measures the recorded evidence. `PreparedExperiment` contains
the segments, artifacts, offline reports, deployment plan and prepared initializations.

This complete example uses the repository's memory components and a temporary output directory.
It needs no simulator service, model weights or GPU.

<!-- runnable -->
```python
from pathlib import Path
from tempfile import TemporaryDirectory

from avsectester.experiment import Experiment, evaluate, load_configuration
from avsectester.segments import ScenarioSegment
from tests.fakes import MemoryDataset

with TemporaryDirectory() as directory:
    dataset = MemoryDataset()
    frames = dataset.frames("scene")
    configuration = load_configuration({
        "dataset": dataset,
        "simulator": {"type": "tests.fakes:MemorySimulator"},
        "avstack": {"type": "tests.fakes:ConstantAVStack"},
        "attacks": {"probe": {"type": "tests.fakes:MinimalAttack"}},
        "segments": (ScenarioSegment("scene", frames[0], frames[-1]),),
        "runs": {"output": str(Path(directory) / "run")},
    })
    Experiment.validate(configuration)
    prepared = Experiment.prepare(configuration)
    result = Experiment.execute(prepared)
    report = evaluate(result, configuration)
    assert not result.failures
    assert not report.metric_errors
    print(report.format_summary())
```

See [automatic local services](../reference/cli.md#automatic-local-services) for CLI and Python use.

## Preparation

Preparation checks scenario IDs, frame boundaries and each attack's and metric's target type.
It checks each start against the configured driving system, shared deployment budget, simulator
timing and startup requirements. An invalid segment fails preparation with its index, scenario,
frame positions and reason. See [deployment tick budgets](attacks.md#online-phase).

All attacks use the same segments. With partitioned segments, their offline phases receive the
`train` and `validation` parts separately, and execution defaults to `test`. Without a split,
offline phases and execution use all segments. See [Segments](segments.md) and
[`runs.parts`](../reference/configuration.md#run-settings).

For each attack in [`artifacts`](../reference/configuration.md#existing-artifacts), preparation
loads the supplied files through the attack's `load_artifacts` and records their source in the
offline report. The remaining attacks run their offline phases.

For [native ROS 2 runs](simulators.md#native-ros-2-control), preparation also saves a clean
origin reference for each selected scenario and execution seed. Execution reads these
references without replaying the recipe. Resume preparation with the external controller stopped
to refresh references after changing a recipe or adding execution seeds.

`PreparedExperiment` retains every segment, including those outside the execution parts.

## Input validation

`validate` and `prepare` reject existing preparation output without `resume=True`.
`load_configuration` checks the segment file's format without accessing dataset contents.
`Experiment.validate_configuration` checks component settings, segment types and target
requirements with the dataset unopened. `Experiment.validate` also checks the dataset, deployment
budget, simulator startup requirements and pending artifact directories without constructing a
runtime or connecting to a service. Resume checks saved inputs, including the segment file's hash.
[CLI exit codes](../reference/cli.md#exit-codes) distinguish input failures from
execution failures.

## Treatments and common origins

The [architecture](../concepts/architecture.md#terms) defines units and comparison groups.
Each enabled treatment starts from the group's common origin. Membership follows
[Evaluation](evaluation.md#comparison-groups). The same configured hooks apply to every treatment.

Execution follows the [deployment tick budget](attacks.md#online-phase).
Unattacked runs do not create an `AttackRuntime`. Each run creates fresh simulator and `AVStack`
state, with cleanup on success, failure or interruption. The
[treatment schema](../reference/configuration.md#run-settings) defines how to enable attacks and
environment overrides.

### Repeating treatments

With [`runs.repeats`](../reference/configuration.md#run-settings), each unit and seed runs all
applicable treatments in configuration order, then repeats that sequence. All rounds share
the seed, start and prepared reference. Each run creates its own attack runtime and hooks.
Only simulators that declare [`can_repeat_runs`](simulators.md), currently CARLA, accept more
than one repeat. NuRec runs once per treatment, unit and seed.

See [Output layout](../reference/cli.md#output-layout) for repeated run directories and
metadata.

## Results and failures

`ExperimentResult.runs` holds every treatment result. `failures` lists failed or incomplete
runs. The `runs.strict` setting raises the first execution error.
See [Run settings](../reference/configuration.md#run-settings).

`TreatmentResult.repeat` is the zero-based repeat number and defaults to zero.
`TreatmentResult.group` and the keys of `ExperimentResult.groups` are
`(segment_index, seed, repeat)`. Each key identifies one comparison group.

With `runs.output` set, execution streams records to disk. After all treatments finish,
`Experiment.execute` reads back the saved logs for the returned result without loading sensor
payloads from observations.

## Save and reload preparation

Preparation checkpoints segments and selection records before the offline phases. Each completed
phase saves its artifacts and report before its name is marked complete. The complete prepared
manifest is written after every configured attack has finished.

`PreparedExperiment.save` and `PreparedExperiment.load` persist and restore artifacts, segments
and reports. Checkpoints save their own copy of imported artifacts using the attack's format, so a
saved preparation no longer needs the source directory. Loading requires an explicit compatible
configuration and trusted preparation files. See
[compatibility rules](../reference/configuration.md#saved-preparation-compatibility) and
[the preparation API](../reference/python-api.md#avsectesterexperimentmodels).

[`prepare CONFIG`](../reference/cli.md#prepare) runs the same phase from the command line.

## Resume interrupted work

Prepare with `resume=True` to reuse completed offline phases. Execute with
`resume=True` to retain runs whose manifest reports completion and matches the expected
metadata. Missing, failed or mismatched runs are retried individually. An already complete group
needs no new initialization.

Execution resume compares `attack_name`, `segment_index`, the complete `segment`, `treatment`,
`seed`, `environment`, `decision_steps`, `selected_decision_steps`, `deployment_ticks` and, for
repeated experiments, `repeat`. The repeat count does not change preparation compatibility.

An interrupted offline phase leaves progress and a partial failed report. Resuming archives that
attack's report directory before restarting its offline phase. The
[CLI resume workflow](../reference/cli.md#preparation-reuse) defines command options and output
handling. [Offline reports](optimization.md) explains phase output.

## Saved maps

Execution reads each selected scene's semantic map once and retains it in
`ExperimentResult.scenario_maps`, including `Unavailable` with its reason. Persistent results
save those maps with the run evidence. `ExperimentResult.load` restores them for
`ComparisonGroup.scenario_map`. Evaluation does not call a dataset to fill in missing maps.

A saved result can be evaluated without opening its dataset. Loading the experiment configuration
for CLI evaluation still requires its segment file. See
[saved preparation compatibility](../reference/configuration.md#saved-preparation-compatibility).
The [CLI output layout](../reference/cli.md#output-layout) defines saved file locations.

## Reproducibility

Keep the configuration, segment file, artifacts and `RunLog` manifests together. Fresh
runtime and hook state isolate treatments. A common seed does not guarantee bitwise-identical
native simulator or model kernels. Sensor noise uses the
[environment seed rules](environments.md#randomness).

## Environment-only robustness experiments

Choose time windows with `WindowSelector` and configure treatments with environment overrides.
Use an `Attack` with empty offline and online phases to satisfy the attack configuration:

<!-- runnable -->
```python
from avsectester.attacks import Attack


class EnvironmentOnlyAttack(Attack):
    pass
```

See [Environments](environments.md) for merge rules and supported conditions.

## Next steps

Read [Attacks](attacks.md), [Environments](environments.md), [Evaluation](evaluation.md)
and [CLI](../reference/cli.md).
