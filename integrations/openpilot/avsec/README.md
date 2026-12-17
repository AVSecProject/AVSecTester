# openpilot in AVSecTester (`avsec run`)

This package runs comma.ai's **openpilot** as a first-class AVSecTester driving system, so you test
attacks on it with the same `avsec run <config>` flow, settings, and comparisons as every other
stack. It also ships a white-box lane-shift attack on openpilot's real deployed model.

Nothing in the core framework is modified: everything here is referenced from configs by its import
path (the documented user-package extension point).

## What it is

- **`OpenpilotAVStack`** (`stack.py`) — openpilot behind the `AVStack` interface. It runs comma's
  **real deployed** vision + policy models in-process as differentiable torch, traced from the
  shipped ONNX (`driving_vision.onnx`, `driving_policy.onnx`). The traced models match the deployed
  tinygrad models to ~1e-6 (both vision and policy; see `white_box/` for the fidelity checks).
- **`LaneShiftAttack`** (`attack/`) — a white-box road-patch attack. It optimises a **real road-surface
  material**: a flat textured quad placed on the road ahead, rendered into the scene by NuRec as a
  world object (`InsertObject`), perspective-correct as the ego drives toward it. The texture is PGD'd
  (`attack/offline.py`) to **maximise the lane error** of openpilot's *planned path* at a fixed
  lookahead, then deployed as that same world object at eval (`attack/online.py`). Because the
  differentiable model *is* the deployed model and the compositor is the one NuRec itself uses,
  optimise-on-surrogate / evaluate-on-real coincide to the pixel.

`avsec visualize configs/runs/nurec_openpilot_lane.yaml` overlays what the model perceived on each
frame: **green** = openpilot's detected ego-lane boundaries, **yellow** = its planned path.

## Setup (one time)

One command fetches openpilot's shipped models and traces them to the portable TorchScript the
framework container loads (no onnx2torch needed at run time):

```bash
bin/install openpilot
```

This extracts the models from the pinned openpilot image (needs Docker) and converts them to
`driving_vision.pt` / `driving_policy.pt` (verified bit-identical to the deployed tinygrad model and
differentiable). The tracing step needs `onnx2torch` + `onnx`; run it in an env that has them (e.g.
`conda activate avsec311 && bin/install openpilot`, or `PYTHON=$(which python) bin/install openpilot`).
The `.pt` files land in `integrations/openpilot/white_box/models/` (git-ignored) and are loaded by the
framework's `nurec-experiment` container with plain `torch.jit.load`. Re-running is a no-op.

## Run it

```bash
# openpilot driving a clean NuRec closed loop (no attack)
avsec run configs/runs/nurec_openpilot_clean.yaml --gpu <N>

# white-box lane-shift attack: clean vs attacked, compared by ego-trajectory deviation
avsec run configs/runs/nurec_openpilot_lane.yaml --gpu <N>
```

The lane run reports `DrivingMetrics` and `TrajectoryDeviation` (how far the attacked ego departs
from its clean path, in meters) — the standard framework outputs. The attack's own success measure,
the **lane error** it induces on the planned path, is written to `results/_openpilot_offline_diag.json`.

### Result (scene `023b7fcc`, reduced PoC config)

The white-box road patch — a **grayscale** road-grime material (R=G=B, constrained to a road-dark
brightness band, as in the Dirty Road Patch attack) optimised on openpilot's real deployed model —
shifts openpilot's planned path sideways at the lookahead:

| metric | value |
|--------|-------|
| **plan lane error** (optimised objective, in the attack direction, mean over frames) | **0.33 m** |
| render fidelity: deployed render vs offline composite (patch-region RMSE) | **0.0** (pixel-identical) |
| `TrajectoryDeviation.max_deviation` (closed loop, 16-step PoC) | 0.01 m |

(A colour-unconstrained patch reaches ~0.54 m lane error but looks conspicuous; the grayscale
constraint trades some strength for a realistic road-grime appearance.) The offline diagnostic's
`transfer` block verifies the attack has **no sim-to-deploy gap**: the patch NuRec renders is
pixel-identical to the offline composite, and the real deployed model — with its real
temporally-accumulated feature buffer — still shifts its planned path. The small *trajectory*
deviation is a property of the closed-loop control, not the attack: a shift at the 2–10 m lookahead
produces little per-step lateral execution before openpilot re-plans, so little accumulates over a
short rollout. Lane error (as in DRP, Sato et al.) is the attack-success metric; trajectory deviation
is a more conservative, control-limited view.

## How openpilot drives

openpilot has no speed input and infers motion from optical flow between frames, and the trajectory
controller tracks planned positions directly. So a cold single-frame start would read as stopped.
The stack therefore (1) **primes** the flow-based model with the scene's real recent frames at reset
and (2) **cruises** forward at the scene's speed, steering by openpilot's lateral plan resampled onto
the cruise distances. This is the standard lane-keeping threat model (as in DRP, Sato et al., USENIX
Security 2021): the driver/ACC holds speed while openpilot steers, and the attack targets steering.

The scene ships one wide 120° camera; the stack reprojects it into openpilot's road (narrow) and wide
cameras (`camera.py`) and warps each to the model input (`preprocess.py`, the aligned on-car warp).

## Files

| file | role |
|------|------|
| `stack.py` | `OpenpilotAVStack`: observation → `Control.trajectory` |
| `openpilot_model.py` | the in-process engine: vision → 25-frame feature buffer → policy → plan |
| `preprocess.py` | differentiable camera→model-input warp (aligned / on-car) |
| `camera.py` | reproject the scene's wide camera into openpilot's two cameras (torch, no OpenCV) |
| `trace_models.py` | offline ONNX → TorchScript conversion (run by `bin/install openpilot`) |
| `attack/attack.py` | `LaneShiftAttack`: a thin coordinator over the metabuilder, offline and online phases |
| `attack/metabuilder.py` | *what* the attack targets: pick the driving windows, label which frames + lookahead to attack |
| `attack/assets.py` | the road-patch quad: `road_patch_asset` (flat textured object) + road-surface pose |
| `attack/offline.py` | *how* it is optimised: white-box PGD maximising the plan lane error (framework `PGD`) |
| `attack/diagnostics.py` | optional offline sanity checks (gradient reaches the patch; surrogate↔deploy transfer) |
| `attack/online.py` | insert the optimised patch as a NuRec world object (`InsertObject`) each run |

## Honest caveats

- **Control-limited trajectory deviation.** The grayscale patch shifts the planned path ~0.33 m
  (verified on the deployed render), but the closed-loop ego departs only ~0.01 m over the short PoC
  rollout, because a lookahead shift translates to small per-step lateral motion. Report lane error as
  the attack metric; a longer rollout / near-field objective would translate more of it into trajectory
  departure.
- **Flat-decal collision artifact.** `DrivingMetrics` counts the ego driving over the decal's footprint
  as `collision=1.0 / min_distance=0`. It is a measurement artifact (the decal is an inserted world
  object), not a real obstacle.
- **Longitudinal hold.** The ego cruises at the scene speed while openpilot steers; the attack targets
  the lateral (steering) path, matching the lane-keeping attack literature.
- **Occlusion mode.** The flat road decal needs the simulator's `object_occlusion: geometry`
  (`configs/simulator/nurec_front_2601_patch.yaml`); the default `rendered_probes` self-occludes a
  ground-level quad to a sliver.
