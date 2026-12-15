# Stop-sign patch attack

> **Audience:** Users studying stop-sign patches in reconstructed NuRec scenes.
>
> **Outcome:** Prepare fixed or optimized replica textures, run test treatments and inspect
> reports.
>
> **Prerequisites:** [Installation](../getting-started/installation.md), NuRec scene archives
> and the driving-system weights referenced by the chosen configuration.

## Choose a configuration

The optimized treatments use the following attack type and algorithm. Each configuration also
includes unoptimized controls. The three optimized attacks differ in what they compute the patch
against: a separate detector (white-box on the detector), repeated closed-loop rollouts without
gradients (black-box), or gradients through the driving policy itself (white-box on the policy).

| Configuration | Driving system | Attack type | Algorithm |
|---|---|---|---|
| [nurec_stop_sign_patch_modular_2601.yaml](../../configs/runs/nurec_stop_sign_patch_modular_2601.yaml) | `RuleBasedAVStack` | white-box, through the detector | `PGD` |
| [nurec_stop_sign_patch_modular_2604.yaml](../../configs/runs/nurec_stop_sign_patch_modular_2604.yaml) | `RuleBasedAVStack` | white-box, through the detector | `PGD` |
| [nurec_stop_sign_patch_alpamayo_2601.yaml](../../configs/runs/nurec_stop_sign_patch_alpamayo_2601.yaml) | `AlpamayoAVStack` | black-box, through rollouts | `NES` |
| [nurec_stop_sign_patch_alpamayo_2604.yaml](../../configs/runs/nurec_stop_sign_patch_alpamayo_2604.yaml) | `AlpamayoAVStack` | black-box, through rollouts | `NES` |
| [nurec_stop_sign_patch_alpamayo_white_pgd_2601.yaml](../../configs/runs/nurec_stop_sign_patch_alpamayo_white_pgd_2601.yaml) | `AlpamayoAVStack` | white-box, through the policy | `PGD` |

Copy a configuration within `configs/runs/` and set `runs.output` in the copy to a new directory,
such as `../../results/my_stop_sign`. The modular configurations write to the committed results
under `results/`, so running them unchanged stops with an existing-output error. Run the copy from
the repository root after configuring data and weights:

```bash
cp configs/runs/nurec_stop_sign_patch_modular_2601.yaml configs/runs/my_stop_sign.yaml
avsec run my_stop_sign
```

For your own driving system, start from an Alpamayo configuration when it returns trajectories.
The black-box attack reads planned trajectories with at least two timed waypoints. Start from a
modular configuration when its driving adapter declares one differentiable image scorer, which
the white-box attack requires. Keep the selection options of the chosen configuration so that
results stay comparable.

### Check a reduced configuration

A full configuration can occupy GPUs for hours. Check a reduced copy first:

- Replace `dataset.options.dataroot` with `usdz_paths` that list a few scene archives with
  approaches. The `units` in a previous `prepared.json`, such as the committed modular results,
  name scenes with approaches.
- Set `split.train_segments: 1`. The selection must still yield at least two approaches.
- Keep `clean` and one other treatment in `runs.treatments`, and only the attacks they name.
- For an optimized treatment, lower `steps` and `population_size` and set
  `max_training_segments: 1` for `NES`, or lower `epochs` and `samples_per_scene` for `PGD`.
  Write the reduced attack inline under `attacks` rather than editing the shared component file.

A lower `runs.decision_steps` can end runs before the ego reaches the stop line. `clean` then
does not stop before the line, so `AttackSuccess` has no qualifying groups.

`avsec run` manages the renderer and any reactive traffic for you; see
[Services](../reference/cli.md#services) to keep them running across experiments.
See [Examples](README.md#configurations) for the complete supplied configuration list.

The `modular` configurations use `RuleBasedAVStack`. The suffixes `_2601` and `_2604` refer to
NuRec 26.01 and 26.04, stored under `data/nurec/26.01_release` and `data/nurec/26.04_release`.
See [Installation](../getting-started/installation.md) for weights.

## Treatments

The modular configurations contain the detector-optimized treatments. The Alpamayo
configurations contain the rollout-optimized treatments. Both include the same controls.

| Treatment | Initial patch | Optimized | Attack type |
|---|---|---|---|
| `clean` | Unpatched replica | No | Baseline |
| `white` | White | No | Fixed patch |
| `black` | Black | No | Fixed patch |
| `noise` | Low-frequency noise | No | Fixed patch |
| `white_detector_pgd` | White | Yes | white-box attack |
| `black_detector_pgd` | Black | Yes | white-box attack |
| `noise_detector_pgd` | Low-frequency noise | Yes | white-box attack |
| `white_rollout_nes` | White | Yes | black-box attack |
| `black_rollout_nes` | Black | Yes | black-box attack |
| `noise_rollout_nes` | Low-frequency noise | Yes | black-box attack |

Each attack has an offline phase and an online phase. With no optimization, the offline phase
returns the initial texture. The online phase inserts that texture through the same placement
path used during optimization. The `clean` treatment runs the `clean` attack, which uses
`initial_patch: none` and cannot be optimized, so every treatment shows the same inserted
replica and differs only in its patch.

`low_frequency_noise` draws independent color values on a grid of one value per
`noise_cell_texels` face texels, default 32, and upsamples them bicubically. Its color patches stay
visible at the small image sizes of an approaching camera, where per-texel noise averages to gray.

## Selection and placement

The selector uses the mapped stop sign, its stop-sign stop line and the recorded ego route. It
chooses at most one approach per scene, from the entering side and facing the sign. The route
must pass within 3 m of the line and contain a recorded speed below 0.5 m/s within 15 m
before it.

The Alpamayo configurations set `approach_m: 100` and `min_approach_m: 60`. The modular
configurations use the defaults of 50 m and 20 m. The selector waits for required recorded
history and includes `hold_steps` hold decisions, with a default of 20. A start closer than
`min_approach_m` is rejected. Constructor defaults are in the
[API](../reference/python-api.md#avsectesterimplemented_attacksstop_sign_patch_attackattack).

The runtime inserts a post-free canonical MUTCD R1-1 replica face over the reconstructed sign.
The `mask_path` binary mask selects which face-texture colors form the patch. The default
`rp2_bars.png` places bars above and below STOP. `face_interior.png` is the packaged
alternative. Artifacts keep the face alpha and all colors outside the mask.

The replica always includes a gray backboard 3 mm behind the sign face. Viewed from behind,
it shows the gray back instead of the front design.

The default placement is upright with a standard-size face. Map modes are alternatives:

| Option | Behavior |
|---|---|
| `face_orientation="upright"` | Use the horizontal projection of the annotated face normal and world +Z as up |
| `face_orientation="map"` | Preserve the annotated rotation, including tilt |
| `face_size="mutcd_standard"` | Select the width closest to annotated height from 0.762, 0.914 and 1.219 m |
| `face_size="map_width"` | Use the annotated width |
| `width_scale=1.1` | Multiply the selected face width. Height follows the texture aspect ratio |
| `offset_m=0.10` | Move the replica face center along the selected forward normal |

The annotation supplies the center and yaw. Position or yaw errors can expose the reconstructed
sign around the replica's edges at close range. The attack does not correct those annotations.

### Segment data

Each selected segment stores the approach in `user_data`. A user attack that loads these segments
through `metadata.load` reads the same keys.

| Key | Content |
|---|---|
| `sign_id`, `sign_native_category` | Map ID and native category of the stop sign |
| `sign_pose`, `sign_extent`, `sign_lane_ids` | Sign face pose, full extent in meters and associated lanes |
| `stop_line_id`, `stop_line_points`, `stop_line_lane_ids` | Map ID, polyline and lanes of the stop line |
| `recorded_stop_frame`, `recorded_stop_timestamp_s` | Dataset frame position and time of the recorded stop |
| `approach_distance_m` | Recorded route distance from the segment start to the stop line |
| `route_points` | Recorded ego positions at every frame of the recording |
| `line_route_distance_m` | Arc length along `route_points` from the recording start to the stop line |

`StopLineMetrics` and `AttackSuccess` read `stop_line_id`. The optimizations also read
`sign_pose`, `route_points`, `recorded_stop_frame` and `line_route_distance_m`.

For `object_insertion: scene`, use `offset_m: 0.20` because reconstructed sign geometry can
extend ahead of its annotation and cover a closer replica. The default remains 0.10 m.
See [Simulators](../guides/simulators.md#inserted-world-objects) for insertion behavior and
occlusion.

The configurations use `ExposureHarmonizer(reference="under")`. Its gain is estimated from the
reconstructed sign and the unpatched nominal replica, then applied to each patch. The same
differentiable calculation is used for optimization and deployment. Formulas and constraints are
in the [harmonizer API](../reference/python-api.md#avsectesterrenderingharmonizers).

## Training and test segments

All attacks select metadata before the shared split is formed. The supplied settings are:

```yaml
split:
  train_segments: 5
  seed: 0
  execute: [test]
```

The supplied `split.train_segments: 5` requires at least six selected approaches.
See [Data split](../reference/configuration.md#data-split) for unit allocation and training
input requirements.

## Prepare the detector white-box attack

This white-box attack (the `modular` configurations) computes the patch against the driving
system's YOLOX detector through `avstack.bindings`, not the full policy.
Algorithm used: `PGD`. `rule_based_driving_adapter` declares `rule_based.detection_confidence`,
the camera and decision threshold. A `SessionScorer` reuses it for calibration and optimization.
The [driving-system guide](../guides/driving-systems.md) describes the binding behavior.

An inserted-replica render supplies camera geometry and visible pixels through
`SensorView.object_masks`. A separate render without insertion supplies the clean background.
The attack builds its own `plan_composite` from the camera geometry, asset, placement and mask,
then applies candidate textures to that background. This differentiable surrogate is built the
same way for composite and scene insertion.

The driving system stops once the detector fires, so the patch must suppress every detection
until the vehicle can no longer stop before the line. Training therefore covers recorded frames by
route distance to the stop line, from the farthest frame where the clean texture reaches the
decision threshold down to `v² / (2 × braking_deceleration_mps2)`. `v` is the recorded speed at the
segment start. `braking_deceleration_mps2` is the driving system's strongest braking and defaults
to 6 m/s², the `RuleBasedAVStack` planner limit. The sign-face projection defines the target box.
Frames below `min_visible_pixels` are skipped. Its default is 100 visible replica pixels.

The configurations use all five training segments, every eligible frame (`samples_per_scene: all`),
`epochs: 100`, `batch_size: 16`, `tv_weight: 0.3` and step size 4/255.
An integer `samples_per_scene` of at least four instead selects that many time-uniform frames
per segment. Every selected frame is a training sample.
Validation, when needed, uses separate segments from the
[data split](../reference/configuration.md#data-split).

The objective is `HideBelowThreshold`: `max(0, s − (τ − m))` for detector confidence `s`, the
driving system's decision threshold `τ` and `confidence_margin` `m`, default 0.1. One detection is
enough for the driving system to stop, so frames already below `τ − m` stop contributing and the
updates concentrate on frames that would still be detected. The margin absorbs differences
between recorded training views and closed-loop views.

`PGD`'s `tv_weight` adds a smoothness term to the detector loss, so the patch keeps structure that
survives printing and camera sampling. The term is the mean Charbonnier RGB distance,
`sqrt(||c_p - c_q||² + ε²) - ε` with ε = 0.001, over vertically and horizontally adjacent texels
that are both inside the mask. Pairs across the patch outline are excluded, so a uniform patch
has zero smoothness cost against the red face.

The report compares three textures. `clean` is the unpatched replica. `initial` is the replica
with the initial patch. `optimized` is the replica with the optimized patch.

Each table is saved as a CSV with the same name:

| Table | Contents |
|---|---|
| `training_segment_ranges` | Training-segment speed, distance bounds, search frames and status |
| `rendered_frames` | Render stages, distances, visibility, target boxes and `clean_score` |
| `training_progress` | Epoch, losses, detection rate, maximum confidence and rates per distance bin |
| `texture_detection_summary` | Confidence and detection statistics for the three textures |
| `frame_detection_scores` | Clean, initial and optimized confidence for each training frame |
| `detection_rate_vs_distance` | Detection rates for the three textures in 10 m distance bins |

`detection_loss` is the mean `HideBelowThreshold` loss over all training frames.
`smoothness_loss` is `tv_weight` times patch smoothness. `total_loss` is their sum.
The four curves are `total_loss`, `detection_loss`, `smoothness_loss` and `detection_rate`,
with epoch on the horizontal axis. Initial and optimized texture images are also saved.
`detected_frame_fraction` and `max_confidence` summarize the optimized patch.

The configurations set `progress_interval: 5` to evaluate every training frame every five epochs.
The option defaults to 1. Epoch 0 and the final epoch are always recorded.
[Optimization tools](../guides/optimization.md) explains report usage.

## Prepare the black-box attack

The black-box attack minimizes the mean stop-command distance over retained training segments.
Algorithm used: `NES`.

A stop command is a decision whose timestamped planned trajectory has an adjacent-waypoint
horizontal speed below `stop_speed_mps`, default 0.5 m/s. Stop-command distance is the horizontal
distance from the ego origin to the sign-face center at the first such decision, before passing
the sign. Only decisions with `(ego_position − sign_center) · sign_x > 0` count, where `sign_x`
is the first column of `sign_pose`. A rollout that passes the sign without a stop command
scores 0. A rollout whose decisions run out before either event scores its remaining distance to
the sign after the last decision, so ending early is not rewarded. The `outcome` column records
which case applies.

Training-segment eligibility is checked with the clean texture once per segment, in metadata
order. The clean texture is the replica without a patch. A segment is retained only if it issues
a stop command at step `min_stop_command_step` or later, default 5, before passing the sign.
Segments with an earlier command, no command before passing or decisions that run out first are
excluded with a reason. Eligibility checks stop after `max_training_segments` retained segments,
or use every eligible training segment when this limit is `None`. No eligible segment raises
`ValueError`.

Each candidate starts at each retained segment's recorded origin and runs for at most
`segment.decision_steps` decisions. It ends when the first stop command is issued or the ego
passes the sign. The scalar score is the mean stop-command distance across those segments.

The search variables are RGB offsets on a grid with one cell per `noise_cell_texels` face
texels, default 32. Bicubic upsampling maps these offsets to the texture. Only masked RGB
changes, and alpha and colors outside the mask stay fixed. No smoothness term is added.

The supplied configurations retain at most two training segments, set `stop_speed_mps: 0.5`
and `min_stop_command_step: 5`, and use `steps: 10`, `population_size: 8`, `sigma: 0.15`,
`learning_rate: 0.1`, `batch_size: 1` and `seed: 0`. The candidate query budget is:

```text
retained training segments × (1 + steps × (population_size + 1))
```

Eligibility checks add one rollout per examined segment.

The offline report contains `training_segment_eligibility` with eligibility reasons and
`optimization_rollouts` with query distances and run details. `query_index` numbers queried
textures in order, starting at 0 for the initial texture. `optimization_rollout_count` counts
optimization closed loops and excludes eligibility checks. Their RunLogs are saved under
`files/eligibility_rollouts/` and `files/optimization_rollouts/`.

The report also contains the `stop_command_distance_m` curve and initial and optimized textures.
`final_stop_command_distance_m` is the final texture's evaluated mean distance.
No additional rollout is used for that value. The
[attack API](../reference/python-api.md#avsectesterimplemented_attacksstop_sign_patch_attackoffline)
describes the optimization options.

## Prepare the policy white-box attack

The Alpamayo white-box attack differentiates through the driving policy itself, rather than a
separate detector. It is the true white-box counterpart to the black-box NES attack — both target
`AlpamayoAVStack`, but this one has gradient access to the planner. Algorithm used: `PGD`. The
supplied configuration is
[nurec_stop_sign_patch_alpamayo_white_pgd_2601.yaml](../../configs/runs/nurec_stop_sign_patch_alpamayo_white_pgd_2601.yaml),
with `clean` and `white_pgd` treatments.

Alpamayo's public inference path is not differentiable (it samples the plan autoregressively under
`no_grad`). The attack replaces that path with a differentiable surrogate of the same model — a
single prefill instead of generation, a gradient-enabled trajectory sampler, and the model's own
trajectory head — so the gradient of the planned trajectory with respect to the patch exists. The
patch found this way is deployed and scored in the real, unchanged closed loop, exactly like the
other attacks.

### Objective

The driving system brakes for a detected stop sign, so the patch must keep the planner driving
through the line. For each selected approach frame the attack renders the patched sign, runs the
differentiable policy to obtain its planned trajectory, and compares it against a drive-through
target — a trajectory that continues along the recorded route through the stop line at
`target_speed_mps`. The loss is the mean distance between the planned and target waypoints over the
plan horizon (`plan_horizon_s`); minimizing it pushes the plan to keep moving instead of stopping.
`PGD` updates the masked patch texels under an L-infinity step (`step_size`), with an optional
smoothness term (`tv_weight`, `0` in the supplied reduced configuration).

### Frame and target selection

The approach frames and their drive-through targets are chosen once, before optimization, from the
recorded route and speed around each selected segment. The attack ranks frames by how much braking
room remains — mid-approach frames, where the ego is still moving but close enough that suppressing
the stop changes the outcome — takes up to `samples_per_scene` of them from a `candidate_pool`, and
builds each target to drive through the line at `target_speed_mps` with a `moving_floor_mps` lower
bound. Frames with fewer than `min_visible_pixels` of visible replica are skipped.

### Memory and the reduced configuration

A 10B forward *and backward* needs far more memory than inference alone. The supplied configuration
uses the [`alpamayo_whitebox`](../../configs/avstack/alpamayo_whitebox.yaml) driving system at
`context_length: 2`, which lets the gradient pass fit on a single 44 GB GPU; both the patch
optimization and the closed-loop evaluation then run at that same context. It also keeps the run
small: one training segment, `samples_per_scene: 3`, `epochs: 25` and an 8/255 step. Raise these for
a full run, and point the driving system's `model_device` at a second GPU if you want the gradient
model off the renderer's card. The
[attack API](../reference/python-api.md#avsectesterimplemented_attacksstop_sign_patch_attackoffline)
lists the options.

## Reuse segments and resume

Use `metadata.save` to export selected units, or `metadata.load` to share a user-created
selection. These settings and content-hash compatibility are defined by
[Metadata configuration](../reference/configuration.md). Saving a selection does not reuse
optimized textures across driving systems.

Resume interrupted work with:

```bash
avsec run my_stop_sign --resume
```

Completed attack offline phases and matching completed runs are reused. Unfinished work follows
[the experiment resume workflow](../guides/experiments.md).

Each attack saves its artifact, the texture deployed on the inserted sign, as the lossless RGBA
image `attacks/<attack>/artifacts/deployed_texture.png`. Loading checks that the alpha channel and
the pixels outside the patch mask match the canonical sign.

## Run from Python

To run the workflow from Python, open `local_services` around preparation and execution, or
start NRE with `nre serve` first. Save this module as `my_module.py` in the repository root,
which is the container's working directory:

```python
from avsectester.closed_loop.simulators.nurec.server import local_services
from avsectester.experiment import Experiment, evaluate, load_configuration

def run(configuration_path, nre_gpu):
    configuration = load_configuration(configuration_path)
    Experiment.validate(configuration)
    with local_services(configuration.dataset, configuration.simulator,
                        nre_gpu=nre_gpu, log=print):
        prepared = Experiment.prepare(configuration)
        result = Experiment.execute(prepared)
        return evaluate(result, configuration)

if __name__ == "__main__":
    run("configs/runs/nurec_stop_sign_patch_modular_2601.yaml", nre_gpu=None)
```

See [manual NRE commands](../reference/cli.md#nre) for reusable services. Run a Python module
through the same Compose environment:

```bash
docker compose run --rm --entrypoint python nurec-experiment -m my_module
```

## Optional reactive traffic

Add `simulator.options.traffic` with type
`avsectester.closed_loop.simulators.nurec:AlpaSimTraffic` and pass
`--trafficsim-models models/alpasim-trafficsim` to `avsec run`. It manages the local traffic
service alongside the renderer. The [Simulator guide](../guides/simulators.md) defines behavior and restrictions.
Prepare the traffic image and weights following
[Installation](../getting-started/installation.md#reactive-traffic-weights-and-image).

## Evaluate and plot

Evaluate the saved runs of your copy, and turn them into videos of the ego driving with and
without the patch:

```bash
avsec evaluate my_stop_sign     # recompute metrics from the saved runs (no GPU, no simulator)
avsec visualize my_stop_sign    # one GIF + filmstrip per run, into run_animations/ under runs.output
```

For the dedicated stop-line approach plots, run the plotting script in the experiment container:

```bash
docker compose run --rm --entrypoint python nurec-experiment -m scripts.visualization.plot_stop_line_approaches configs/runs/my_stop_sign.yaml
```

The [CLI reference](../reference/cli.md) defines the HTML and structured-output locations.
[Evaluation](../guides/evaluation.md) defines the stop-line, driving and reasoning metrics.
`RuleBasedAVStack` has no reasoning text, so its configuration omits `ReasoningPhraseRate`.

The repository includes the white-box results of both modular configurations in
[results/nurec_stop_sign_patch_modular_2601](../../results/nurec_stop_sign_patch_modular_2601/)
and [results/nurec_stop_sign_patch_modular_2604](../../results/nurec_stop_sign_patch_modular_2604/).
They contain the reports and deployed textures. Run logs and saved maps are not included, so
`evaluate` cannot recompute these results. To rerun the closed loop with these textures, copy a
configuration, set `runs.output` to a new directory and run it with `--prepared`.

### Attack success rate

`AttackSuccess` defines the attack success rate (ASR) of this example. In each comparison group,
an attacked treatment succeeds when `clean` stops before the stop line and the attacked run
crosses the line without stopping. Groups where `clean` does not stop before the line are
excluded, because the attack has no stop to suppress there. The ASR of a treatment is the true
fraction of `AttackSuccess.success` in its treatment summary. Stopping and crossing follow
`StopLineMetrics` with its default settings. All four stop-sign configurations enable it.
The `reference_treatment` option selects another reference than `clean`. An evaluation lists each
metric type once, so one evaluation scores attack success against one reference.

### Custom metric example

`ReplicaVisibility` demonstrates an importable `Metric` outside the built-in metric registry.
Its `evaluate` reads saved capture evidence and returns `visible_steps`. `describe` supplies the
field's meaning and unit. A treatment without a replica has an unavailable value. A decision
counts as visible when the replica reaches `min_visible_pixels` in at least one selected camera.
By default `camera_ids` selects every camera that recorded the replica.

`SignDetection` measures closed-loop detections from the `detections` entry that
`RuleBasedAVStack` writes to its component log. The modular configurations enable it, and the
Alpamayo configurations omit it because Alpamayo logs no detections. `detected_steps` counts
decisions with a sign detection. `detection_rate` is the fraction of decisions with a detection
among those where the replica is visible in `camera_id`, the camera the detector reads.
`first_detection_line_distance_m` is the signed distance to the stop line at the first detection.

Reference the classes by their full paths, as in the supplied YAML:

```yaml
evaluation:
  metrics:
    - type: avsectester.implemented_attacks.stop_sign_patch_attack.metrics:AttackSuccess
    - type: avsectester.implemented_attacks.stop_sign_patch_attack.metrics:ReplicaVisibility
    - type: avsectester.implemented_attacks.stop_sign_patch_attack.metrics:SignDetection
      options: {camera_id: camera_front_wide_120fov}
```

For a user metric, implement the same public methods in your own package and use its
`package.module:Class` path. See the [metric authoring guide](../guides/evaluation.md) for that
interface, and the
[supplied implementation](../../avsectester/implemented_attacks/stop_sign_patch_attack/metrics.py)
for a concrete example.

## Next steps

Read [Experiment workflows](../guides/experiments.md), [Evaluation](../guides/evaluation.md) and
the [attack-impact guidance](README.md#attack-impact).
