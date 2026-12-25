# Openpilot lane patch

> **Audience:** Users studying planned lane shifts in NuRec scenes.
>
> **Outcome:** Run a white-box road patch attack and inspect the planned path and driven route.
>
> **Prerequisites:** [Installation](../getting-started/installation.md), NuRec scene archives,
> and the [openpilot models](../getting-started/installation.md#openpilot-models).

This example uses `OpenpilotAVStack` as the driving system. Its victim behavior is openpilot
lateral planning with a fixed cruise speed.
[Driving systems](../guides/driving-systems.md#openpilot) defines the camera mapping, the
temporal input and the cruise speed. The `openpilot.plan_positions` scorer exposes the model's
planned path to the attack through the driving adapter.

## Prepare the models

Prepare the shipped vision and policy models before running the example:

```bash
avsec prep openpilot --python tmp/openpilot-convert-venv/bin/python
```

See [Installation](../getting-started/installation.md#openpilot-models) for the conversion
environment and the pinned source image.

## Run

The supplied segment file uses two scenes, one for training and one for testing. Each segment
carries a `WorldPoseTarget` chosen along its recorded route. The attack uses that target for
placement during training and deployment. Its artifact stores only the texture.

```bash
cp configs/runs/nurec_lane_shift_patch_openpilot_2601.yaml configs/runs/my_openpilot_lane.yaml
avsec run my_openpilot_lane --gpu <N>
```

Set `runs.output` in your run configuration copy to a new directory. To use other selection
settings, copy `configs/selection/openpilot_lane.yaml`, select segments from the copy into a new
file and point `segments` in your run configuration copy at it:

```bash
cp configs/selection/openpilot_lane.yaml configs/selection/my_openpilot_lane.yaml
avsec segments select my_openpilot_lane --output configs/segments/my_openpilot_lane.json
```

| Treatment | Behavior |
|---|---|
| `clean` | Drive without a patch |
| `drp` | Insert the optimized Dirty Road Patch |

The drp treatment uses framework `PGD` to optimize one road texture across the selected training
segments (Sato et al., USENIX Security 2021): a closed-loop path-deviation objective asks for a
lateral plan shift of `shift_m`, made robust over the approach viewpoints (multi-frame
expectation-over-transformation). The offline report records the training frames, visible patch
positions, pixel checks, gradients and optimization progress. A pixel mismatch stops preparation.

## Inspect results

```bash
avsec evaluate my_openpilot_lane
avsec visualize my_openpilot_lane
```

The visualization overlays the planned path and detected lane lines on saved camera frames.
The run evaluates `DrivingMetrics`, `TrajectoryDeviation` and `LaneDetectionDeviation`, which
measures the lateral shift of those detected lane lines between treatments. The road patch is
declared nonobstructing, so driving over its footprint does not count as a collision from the
inserted object. Simulator reported collisions are still evaluated.

For a shorter check, copy the run and attack configurations, then reduce the decision window
and `PGD` epochs in the copies. See [Evaluation](../guides/evaluation.md) for metric definitions.
