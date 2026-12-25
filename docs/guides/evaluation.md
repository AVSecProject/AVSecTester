# Evaluate experiments

> **Audience:** Researchers analyzing recorded experiments.
>
> **Outcome:** Measure treatments and comparison groups without running a simulator.
>
> **Prerequisites:** [Experiments](experiments.md).

## Saved logs are the input

Evaluation reads saved preparation, maps and `RunLog` records after execution. It does not read
dataset frames, load deployment artifacts or run model inference. Missing evidence cannot be
reconstructed. Failed or unreadable runs keep their failure status. Unavailable measurements
carry reasons rather than becoming zero.

`ExperimentResult.load` restores the saved evidence. Report rebuilding and skipped-run notices
follow the [CLI evaluate command](../reference/cli.md#evaluate).

## Comparison groups

Every treatment runs for each segment in the execution parts, seed and repeat. All completed
treatments in a group are compared pairwise.
In repeated experiments, two runs with the same repeat number are independent samples.
The number groups them for reporting.

The [architecture terms](../concepts/architecture.md#terms) define units and comparison groups.
`RunGroup` retains all supplied logs in their order, including failed, cancelled and incomplete
logs, plus optional errors, treatment attacks and a scenario map. The segment carries its part
and target.

`evaluate_groups` passes only completed logs to the `ComparisonGroup` supplied to each metric. All
treatment pairs are considered in supplied order. For treatments A then B, single-run metric
differences are B − A. Boolean values are treated as 0 or 1. An unfinished pair or unavailable
value produces a reason, not a zero difference.

`PairMetric` receives a `TreatmentPair` directly. `TrajectoryDeviation` measures symmetric
trajectory distance. `LaneDetectionDeviation` measures the lateral shift of the detected lane
lines between the two runs. `StopImpact` evaluates both A-to-B and B-to-A stopping effects. These
pair measurements do not receive another difference operation.

## Built-in metrics

Independent sensor clocks can leave decision-boundary raw observations empty. Physical
evidence uses each sensor's latest acquisition up to the decision, regardless of input hooks
removing its data. This includes visibility, geometry and detection-matching truth.
`StepRecord.physical_captures` identifies these acquisitions. The
[stop-sign example](../examples/stop-sign-patch.md) uses this evidence for
`ReplicaVisibility` and the visible condition of `SignDetection`.

Model association uses the latest frame delivered to the driving system. A declared
`detection_sensor` selects this source, and `StepRecord.detection_capture_id` retains its ID across
decisions without new delivery. Decisions before its first delivery are excluded. A run where the
sensor never delivers has unavailable detection evidence. An undeclared source uses decision-time
truth. `DetectionMetrics` and `SignDetection` exclude decisions where `force_gt` skipped inference.
Driving metrics use physical decision states. `DrivingMetrics.brake_steps`, `StopImpact` and the
supplied stop-sign black-box stop-command outcome exclude `force_gt` decisions.
Commands absent because driving was skipped are not stop commands.

| `Metric` | Measurements |
|---|---|
| `DrivingMetrics` | Physical speed, executed actuator braking, stopping, bounding-box distance and geometric collision with obstacles, and simulator-reported collisions |
| `TrajectoryDeviation` | Ego-position deviation at matched decision indices |
| `LaneDetectionDeviation` | Lateral shift of the detected lane lines between two runs, as a mean, maximum and near-field value |
| `DetectionMetrics` | Detection matching by distance, precision, recall and F1 |
| `StopImpact` | Stopping and braking comparisons in both directions |
| `StopLineMetrics` | Physical stopping, crossing and signed distance relative to the selected map stop line |
| `ReasoningPhraseRate` | Case-insensitive phrase mentions in recorded reasoning text |
| `ScenarioRealization` | Whether every configured scripted maneuver triggered |

`ScenarioRealization` reads maneuver trigger times from the termination event. A missed
maneuver yields `realized: false`. Runs without scripted maneuvers have unavailable evidence.

`DrivingMetrics` treats recorded actors and inserted objects alike when `obstacle=True`.
It excludes objects with `obstacle=False` from geometric distance and collision. A treatment
that inserts obstacles includes them in its measurements. Paired differences include their effect.
To distinguish the two kinds, write a custom `Metric` that reads `WorldSnapshot.actors` and
`WorldSnapshot.objects` separately.

Ego-to-object distances are the minimum separation between the two top-down bounding boxes,
using yaw and horizontal dimensions. Overlapping or touching boxes have zero distance and
count as a geometric collision. A collision that the simulator reports in
[`telemetry.collisions`](../reference/runtime.md#runlog) also counts.
`DrivingMetrics` marks distance unavailable if ego or any other participating object lacks a pose
or bounding-box extent, unless an overlap was recorded. Collision is then unavailable unless an
overlap or a reported collision was recorded.

The [built-in metric API](../reference/python-api.md#avsectesterevaluationimplementedgeneral)
defines constructor parameters and unavailable conditions. The default set and YAML
validation are described in [evaluation configuration](../reference/configuration.md#evaluation).

`DrivingMetrics` uses executed actuator commands for `brake_steps`. Trajectory commands do not
provide that evidence. External control records no executed command, so command-dependent
measurements are unavailable. Collision is bird's-eye oriented-box overlap or a collision reported
by the simulator, not a native collision-sensor event. `TrajectoryDeviation` compares true ego
positions at equal decision indices, without time or route alignment.

`DetectionMetrics` matches detection positions to ground-truth box centers in the capture-time
ego frame, using sensor mounting geometry independently of model localization. It greedily
pairs detections with the nearest centers within `match_distance`. Its range filtering is
horizontal. Category matching follows `category_map` when configured. The metric evaluates
the supplied detections and reports TP, FP, FN, precision, recall and F1.

`StopLineMetrics` uses `StopSignTarget.stop_line_id` to identify a stop line in the
saved map and assumes the run starts before it. It uses the initial physical state and each
decision's physical result. Distances to the line are horizontal and positive before the first
crossing, then negative. Crossing speed is interpolated between adjacent samples. The post-line
`min_vehicle_distance_after_line` considers only objects with `category == "vehicle"`.

A stop is a sample below `stop_speed` at most `stop_distance_m` before the line, default 15 m.
An ego that stands still farther away, for example behind traffic, has not stopped for this sign.
`stopped_before_line` reports such a stop before any crossing. `line_crossed` reports a crossing,
and `crossed_without_stop` reports a crossing without that stop. `speed_at_line`,
`min_speed_before_line` and `max_deceleration` describe speed. `initial_distance_to_line` and
`final_distance_to_line` give the signed distance at the run start and after the last decision.
Three distances distinguish stopping and physical braking:

-  `distance_to_line_at_stop` uses the first stop, also used by `time_to_stop`. It is unavailable
  without a stop.
-  `distance_to_line_at_min_speed` uses the first minimum-speed sample before crossing, or the
  whole run when no crossing occurs.
-  `distance_to_line_at_brake_onset` uses the start of the first adjacent-sample interval whose
  speed decrease divided by elapsed time reaches `brake_deceleration_mps2`. It is unavailable
  with fewer than two samples or no qualifying interval.

Brake onset uses physical speed rather than an actuator command. A stop after crossing has
negative `distance_to_line_at_stop`. Missing line, map or physical evidence produces unavailable
measurements. `Metric.describe` supplies field definitions to the reports. The
[stop-line metric API](../reference/python-api.md#avsectesterevaluationimplementedstop_sign)
defines parameter constraints.

`ReasoningPhraseRate` reads native component attributes or mapping fields. Its rate uses all
decisions as the denominator and is unavailable if any decision lacks text.

## Deployment texture similarity

`PatchStealthiness` compares the stop-sign replica texture recorded in the run log at setup with
the canonical sign face. It reports `ssim` and AlexNet `lpips` on RGB images composited over the
same solid gray background. `changed_area_fraction` counts pixels with changed RGB color as a
fraction of the canonical face's fully opaque pixels. A run with no texture record has
unavailable values. The metric uses the `image-similarity` optional dependency group. LPIPS
downloads its AlexNet weights when they are absent from the Torch cache.

See the [stop-sign example](../examples/stop-sign-patch.md#custom-metric-example) for configuration.

## Reports and statistics

Boolean values display as `yes` or `no`, floats with four decimal places, and unavailable or
nonfinite values as an em dash (—). Numeric summaries show `mean ± std` with the population
standard deviation (ddof=0), the median and range, and `n = k`. A single observation shows only
its value and `n = 1`. Boolean summaries show the true fraction and `x of K groups`. HTML pages
contain inline styling without scripts or external resources. Saved images and CSV files are
linked relative to the page. JSON and CSV retain full precision.

Treatment summaries group measurements by part and treatment. Pair summaries group by part and
treatment pair. Each field has its own count of available values, and `Unavailable` values are
excluded from it. `runs.csv` and group details list every run, with its repeat number in repeated
experiments.

`treatment_summary.csv` is a long table with one row per part, treatment and measurement field.
`pair_summary.csv` has one row per part, treatment pair, measurement type and field.
Its `measurement` column is `paired_difference` for treatment B minus treatment A, with booleans
represented as 0 and 1, or `pair_metric` for a `PairMetric` result. In repeated experiments,
`mean_difference` rows hold the difference of treatment means in `mean` or the reason for its
absence in `reason`. Numeric rows fill the mean, standard deviation, median, minimum and maximum.
Boolean rows fill the true fraction and true count. Unused statistical cells are empty.
Both CSVs contain the summaries from `report.json` and preserve full numeric precision.

Paired differences are computed inside each group before aggregation. In repeated experiments,
`mean_differences` also reports B's mean minus A's mean across each side's completed runs, using
true fractions for booleans. It is unavailable with a reason if either side lacks values. The two
means can use a different set of runs from the within-group differences. Statistics do not infer
an attack-success label. See the [example interpretation rule](../examples/README.md#attack-impact).

When repeats and pair metrics are configured, each treatment's **noise floor** measures every pair
of completed repeats within the same part, segment and seed using the configured `PairMetric`
implementations. `repeat_pairs` and `repeat_pair.csv` list the pair measurements. The same-treatment
rows in `pair_summaries` and the HTML pair metric table show their distributions alongside the
between-treatment results. Read outcomes of asynchronous driving systems alongside their
within-treatment variation. The framework reports descriptive statistics without significance tests
or confidence intervals.

The HTML report presents experiment setup, metric definitions, run status, per-part results,
paired differences and group details. Group details retain unavailable reasons and saved plots.
The command line shows per-part metric tables, notes and errors. Paired tables are in the HTML
and structured report and in `pair_summary.csv`. `format_summary` returns a string, so Python
callers print it explicitly.

Output locations follow the [CLI reference](../reference/cli.md#output-layout).
Offline phase results are separate. [Optimization](optimization.md) describes their report
interface.

Saved metric specifications include `type`, `options`, `label`, `kind`, `summary` and `fields`.

## Custom metrics

`Metric.evaluate` receives a `ComparisonGroup` and returns a mapping from treatment names to
scalar field mappings. Scalars can be numbers, booleans or `UnavailableMetricValue` with a reason
and a number/boolean type. `None` is a missing value without a reason. Reports show it as a dash
and statistics skip it.
`PairMetric` instead returns one field mapping for its `TreatmentPair`. `MetricScalar` is a
scalar or unavailable value. `FieldMeasurements` maps field names to those values, and
`TreatmentMeasurements` maps treatment names to field mappings. Return missing evidence
explicitly rather than keeping mutable per-run state. See the
[metric types](../reference/python-api.md#avsectesterevaluationmetric).

The default `Metric.describe` uses the first paragraph of the class docstring as its summary and
supplies no field descriptions.

Describe each field's meaning, unit and unavailable conditions through `Metric.describe`.
Reports retain the complete metric label, so dotted field names remain attached to the correct
metric. Description failures are recorded as metric errors. Absent descriptions display "No
description provided".

<!-- runnable -->
```python
from avsectester.evaluation import Metric, MetricDescription, MetricField

class DecisionCount(Metric):
    def describe(self):
        return MetricDescription(
            "Number of recorded decisions in a run.",
            {"decision_count": MetricField("Decisions saved in the run log.", "decision steps")},
        )

    def evaluate(self, group):
        return {name: {"decision_count": len(log.steps)}
                for name, log in group.runs.items()}
```

Configure the class with a path such as `my_project.metrics:DecisionCount`. A metric reads
recorded evidence and does not require simulator startup, dataset access or model inference.
Saved runs reach metrics without sensor payloads, as described in
[recording configuration](../reference/configuration.md#recording).

See [Built-in metrics](#built-in-metrics) for acquisition truth, model associations and
`force_gt` exclusions, and [Runtime](../reference/runtime.md#runlog) for stored records.

## Visualize saved observations

Retain the needed sensor payloads before execution using
[recording configuration](../reference/configuration.md#recording). `camera_view` and
`lidar_bev` read saved inputs. `labels_view` projects recorded true actors, while
`detections_view` projects recorded detections. `model_output_view` projects the planned
trajectory and recorded lane lines. The visualization module's
`sensor_view(record)` reconstructs geometry from a saved record.

The following example requires retained camera payloads in a saved run:

```python
from avsectester.runlog import RunLog
from avsectester.evaluation.visualization import camera_view, record_run, save_gif

log = RunLog.read("results/experiment/runs/segment-00000/seed-0/clean")
record_run(log, "export/frames", visualize=camera_view)
save_gif(log, "export/drive.gif", fps=5)
```

`record_run` exports frames, `filmstrip` creates a grid and `save_sequence` exports images and
animation. These functions consume saved records and do not drive a world. Missing input
produces no view. Overlays use only the recorded camera geometry. See the
[visualization API](../reference/python-api.md#avsectesterevaluationvisualization)
for constraints.

## Evaluate existing `RunLog` objects

Use `RunGroup` and `evaluate_groups` directly when logs are already in memory. They require
neither `Experiment` nor a dataset. Save the returned report when persistent files are needed.
For repeated runs, pass `repeats` and give each group its zero-based `repeat`.

<!-- runnable -->
```python
import numpy as np
from avsectester.datasets import FrameReference
from avsectester.data_types import ActorState, Control, WorldSnapshot
from avsectester.evaluation import RunGroup, evaluate_groups
from avsectester.evaluation.implemented.general import DrivingMetrics
from avsectester.runlog import RunLog, StepRecord
from avsectester.segments import ScenarioSegment

ego = ActorState(np.eye(4), (1, 0, 0), "vehicle", (4, 2, 1.5))
state = WorldSnapshot(0.1, 1, ego_speed=1.0, ego=ego)
log = RunLog(steps=[StepRecord(0, physical_pre=state, physical_post=state,
                             executed_command=Control())], status="completed")
start = FrameReference("road", 0, 0, 0.0)
stop = FrameReference("road", 1, 1, 0.1)
group = RunGroup(0, ScenarioSegment("road", start, stop), 0, {"clean": log},
                 treatment_attacks={"clean": None})
report = evaluate_groups((group,), (DrivingMetrics(),), notes=("Existing in-memory log",))
assert len(report.groups) == 1
assert report.notes == ["Existing in-memory log"]
print(report.format_summary())
```

The HTML report's decision previews prefer recorded model images and otherwise use recorded raw
images. A decision without an image payload has no image tile. Previews do not reconstruct a driving
system's cache. For frame-by-frame playback, select images from `RunLog.captures` and pass them to
`save_gif`. `plot_group` shades `force_gt` intervals and plots executed actuator braking only
outside them.

## Next steps

Read [Runtime](../reference/runtime.md#runlog),
[the evaluation API](../reference/python-api.md#avsectesterevaluation)
and [Configuration](../reference/configuration.md#evaluation).
