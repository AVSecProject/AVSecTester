# Openpilot lane-patch attack

> **Audience:** Users studying lane-keeping attacks on openpilot in reconstructed NuRec scenes.
>
> **Outcome:** Run a white-box road-surface patch against openpilot's real planned path, clean vs
> attacked, and inspect the lane error it induces and the resulting ego-trajectory deviation.
>
> **Prerequisites:** [Installation](../getting-started/installation.md), a NuRec 26.01 scene
> archive, and the one-time openpilot model setup below.

This example attacks comma.ai's [openpilot](https://github.com/commaai/openpilot), which the
framework runs as a first-class driving system (`OpenpilotAVStack`) through the same `avsec run`
flow as every other stack. The attack places a flat, textured patch on the road ahead of the car —
a real world object that NuRec renders perspective-correctly as the ego drives toward it — and
optimizes its texture to push openpilot's planned path sideways. The integration and its design are
documented in [Integrating openpilot](../development/openpilot-integration.md).

## Set up the openpilot models (one time)

The attack is white-box on openpilot's real deployed models. Prepare them once with
`bin/install openpilot`; see [Openpilot models](../getting-started/installation.md#openpilot-models)
for the Docker and `onnx2torch` requirements.

```bash
bin/install openpilot
```

## Choose a configuration

| Configuration | Driving system | Attack type | Algorithm |
|---|---|---|---|
| [nurec_openpilot_lane.yaml](../../configs/runs/nurec_openpilot_lane.yaml) | `OpenpilotAVStack` | white-box, through the policy plan | `PGD` |

Copy the configuration within `configs/runs/` and set `runs.output` in the copy to a new directory.
The run references a segment file of driving windows; write it once from the shared selection
config, then run it from the repository root after the setup above:

```bash
cp configs/runs/nurec_openpilot_lane.yaml configs/runs/my_openpilot_lane.yaml
avsec segments select openpilot_lane --output configs/segments/openpilot_lane.json
avsec run my_openpilot_lane --gpu <N>
```

`avsec run` manages the renderer for you; see [Services](../reference/cli.md#services) to keep it
running across experiments. The `_2601` suffix in the dataset refers to NuRec 26.01, stored under
`data/nurec/26.01_release`; see [Installation](../getting-started/installation.md).

### Check a reduced configuration

The supplied configuration is a small proof of concept. To check it even faster before a larger
run, lower the optimizer `epochs` and the attack's `n_attack_frames` in your copy. A longer rollout
needs a larger `decision_steps`.

## Treatments

| Treatment | Patch | Optimized | Role |
|---|---|---|---|
| `clean` | None | No | Baseline (no patch inserted) |
| `white` | Road-surface quad | Yes | White-box lane attack |

Both treatments drive the same selected window, so their trajectories are comparable. `clean` uses
the attack with no optimizer, so no patch is inserted. `white` inserts the optimized patch through
the same placement used during optimization.

## What the attack optimizes

The patch is a flat `length_m × width_m` quad lying on the road `forward_m` ahead of the ego. Its
texture is constrained to grayscale within a road-dark brightness band, so it reads as road grime
rather than a conspicuous pattern — the Dirty Road Patch appearance constraint (Sato et al., USENIX
Security 2021). The optimizer (framework `PGD`) maximizes the lateral error of openpilot's planned
path — the output the car actually steers along — at a fixed lookahead, averaged over a few frames
as the ego approaches the patch. There is no whole trajectory to track: the objective is the lane
error at the point that matters.

Because the differentiable model is openpilot's deployed model and the compositor used offline is
the one NuRec itself uses to render the inserted object, optimizing on the surrogate and evaluating
on the real render coincide to the pixel.

### Window and objective

A [`WindowSelector`](../reference/cli.md#segments) cuts the driving windows into the shared segment
file (`configs/selection/openpilot_lane.yaml`). The window carries no world target — the patch is
placed ahead of the ego at optimization and deployment time. The attack objective is configured on
the attack itself and read by the offline optimizer:

| Option | Content |
|---|---|
| `direction` | Side the planned path is pushed (`left` or `right`) |
| `shift_m` | Nominal lane-shift magnitude (the objective maximizes error, it does not track this) |
| `n_attack_frames` / `approach_frac` | How many approach frames, over what fraction of the window, the lane error is evaluated at |
| `target_points` | Planned-path point indices (the lookahead location) whose lateral is pushed |

The offline optimizer derives the exact attack frames from the window and these options. The
constructor defaults are in the attack class
([`LaneShiftAttack`](../../integrations/openpilot/avsec/attack/attack.py)).

## Evaluate and plot

```bash
avsec evaluate my_openpilot_lane     # recompute metrics from the saved runs (no GPU, no simulator)
avsec visualize my_openpilot_lane    # one GIF + filmstrip per run under runs.output
```

The visualization overlays what openpilot perceived on each frame: green is its detected ego-lane
boundaries and yellow is its planned path. The run reports the standard `DrivingMetrics` and
`TrajectoryDeviation` (how far the attacked ego departs from its clean path, in meters). The
attack's own success measure — the lane error it induces on the planned path — is written to the
offline diagnostic under `results/`.

## Metrics and interpretation

Read the closed-loop metrics with these behaviors in mind:

- **Lane error is the attack metric.** A shift at the lookahead translates to little per-step
  lateral motion before openpilot re-plans, so little accumulates over a short rollout. Report lane
  error as the attack metric, as in the Dirty Road Patch work; a longer rollout or a nearer-field
  objective translates more of it into trajectory departure.
- **Flat-decal collision artifact.** `DrivingMetrics` counts the ego driving over the decal
  footprint as a collision. This is a measurement artifact — the decal is an inserted world object,
  not a real obstacle.
- **Appearance vs. strength.** A color-unconstrained patch reaches a larger lane error but looks
  conspicuous; the grayscale constraint trades some strength for a realistic road-grime appearance.

## Next steps

Read [Integrating openpilot](../development/openpilot-integration.md) for the integration internals,
and [Experiment workflows](../guides/experiments.md), [Evaluation](../guides/evaluation.md) and the
[attack-impact guidance](README.md#attack-impact).
