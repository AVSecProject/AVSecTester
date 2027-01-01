# Select scenario segments

> **Audience:** Experiment authors defining reusable inputs.
>
> **Outcome:** Select scenario windows and save their targets and partitions.
>
> **Prerequisites:** [Installation](../getting-started/installation.md) and the dataset
> used for selection.

## Choose inputs

A segment specifies a scenario, a start frame, a terminal frame and an optional target.
Decisions use the inclusive start and stop before the terminal frame. Write a selection YAML
with a dataset, a simulator and a selector:

```yaml
dataset: ../dataset/carla_lead_lidar.yaml
simulator: ../simulator/carla.yaml
selector:
  type: WindowSelector
  options:
    decision_steps: 20
    max_segments: 2
```

Paths are relative to the YAML file. Set `history` to cover the driving system's recorded context
requirements. Use the run's `timing` settings, including any recorded-motion duration. Set
`deployment_ticks` to cover the run's total attack and hook setup budget at the window start.
The selector's geometry must match the attack's geometry, including assets, size, placement and
orientation when applicable. Use `environment` for clean frame generation and rendering settings.
See the [selection configuration reference](../reference/configuration.md#selection-configuration)
for all keys and defaults.

The simulator may generate frame data or render clean images. Selection runs without a driving
system, attacks or hooks. It checks the timing and startup requirements of each returned window
with the configured simulator. Unsupported starts are skipped with a recorded reason. Other
startup failures stop selection. The [CLI](../reference/cli.md#segments) manages NuRec services
and expects a running CARLA server when a selector needs one.

```bash
avsectester segments select configs/selection/carla_phantom.yaml \
  --output configs/segments/my_phantom.json
```

The destination must be new. The command prints scenario and segment counts.
The JSON file records the dataset type and options, selection settings, frame boundaries, targets
and a status with reasons for each scenario. The format is `avsectester.segments` version 1.
In a run configuration under `configs/runs/`, set `segments: ../segments/my_phantom.json`. The
path is relative to the run configuration.

## Partition by scenario

Without `split`, every segment is unpartitioned. Every segment from one scenario has the same
part. Scenarios recorded at the same place also have the same part, so a test scenario never shows
an intersection from training. Two scenarios share a place when recorded ego positions in their
segments are at most 50 m apart on Earth. This needs `Dataset.ecef_from_world`, which NuRec
supplies. Scenarios from other supplied datasets are assigned independently.

A random split assigns only scenarios with selected segments. Proportions sum to one and use
largest-remainder rounding for scenario counts. The seed shuffles places before assignment. Counts
can differ from the rounded numbers when several scenarios share a place:

```yaml
split:
  random:
    train: 0.6
    test: 0.4
    seed: 0
```

A manual split lists scenario IDs. Unlisted scenarios are recorded as skipped. Selection fails when
the lists separate scenarios recorded at the same place.

```yaml
split:
  manual:
    train: [training-scene]
    test: [held-out-scene]
```

Use `train`, `validation` and `test`. Scenario IDs must be known and unique in a manual split.
A part with a positive ratio or listed scenarios must contain at least one segment. See
[Run settings](../reference/configuration.md#run-settings) to choose execution parts.

## Built-in selectors

| Selector | Window and target |
| --- | --- |
| `WindowSelector` | Fixed decision windows or one full scenario. No target, or the `InsertionTarget` of an explicit `placement` |
| `StopSignSelector` | A visible recorded approach with sign and line IDs, the recorded stop frame and route distance to the crossing |
| `VisibleInsertionSelector` | A visible fixed or attached insertion with an `InsertionTarget` |
| `VisibleHostSelector` | A visible host and mount with an `InsertionTarget` |
| `ClosingVehicleSelector` | The window in which the ego closes in most on the vehicle ahead, with an `InsertionTarget` |
| `RoutePlacementSelector` | A pose ahead of the ego using the simulator's route mode, with a `WorldPoseTarget` |

A stop-sign approach starts after the last recorded turn and after any earlier stop line whose
sign or traffic light addresses the recorded vehicle. Scenarios whose remaining approach is
shorter than `min_approach_m` are rejected. `max_heading_change_deg` sets which heading change
counts as a turn, default 30 degrees.

Stop-sign visibility uses the named camera's calibration and recorded ego poses. Set `camera`,
`max_view_angle_deg`, `min_pixel_height` and `min_visible_duration_s` for a continuous visible
interval within the selected approach through the recorded stop. The whole face must project
into the frame. The geometric check does not test occlusion. The supplied selections use the
front-wide camera, 45 degrees, 12 pixels and one second. See the
[`StopSignSelector` API](../reference/python-api.md#avsectesterselectionimplementedstop_sign)
for approach and window options.

## Implement a selector

Implement `SegmentSelector.select(view)` and return `ScenarioSegment` records with `part` unset.
Use the view to read frame data, the recorded trajectory, the map or camera calibrations.
Check `can_start_at` for the configured history and deployment budget at a window's first frame,
and `can_observe_at` for the history of later frames. Use `record_reason` to explain rejected
candidates. `split_segments` cuts runs of eligible frames into fixed windows.
Selectors that only read recorded data can set `requires_simulator_services = False` to skip
automatic NuRec service startup in the CLI. Python callers can use `load_selection_configuration`
and call `select` on the loaded configuration with the required services available.

Use a built-in target or define an importable dataclass extending `SegmentTarget`. A segment file
records the target's `module:Class` path and loads the class from that path. Use trusted segment
files. Store plain JSON values for target fields and normalize them in the target constructor.
Override `validate_window` to reject windows that do not fit the target, for example when the target
refers to a frame.

## Next steps

Use the selected file in [Experiments](experiments.md) and read the
[configuration reference](../reference/configuration.md#segments).
