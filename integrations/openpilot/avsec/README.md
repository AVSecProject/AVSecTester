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
- **`LaneShiftAttack`** (`attack/`) — a white-box road-patch attack. It PGDs a patch on the real
  vision model's lane-line outputs (`attack/offline.py`) through the exact eval chain, then
  composites the patch into the camera frame at eval (`attack/online.py`). Because the differentiable
  model *is* the deployed model, optimise-on-surrogate / evaluate-on-real coincide.

## Setup (one time)

Trace the shipped models to the portable TorchScript the framework container loads (no onnx2torch
needed at run time). In an env that has `onnx2torch` + `onnx` (e.g. conda `avsec311`):

```bash
# 1. extract the shipped models from the pinned openpilot image
bash integrations/openpilot/white_box/extract_model.sh
# 2. convert + trace to driving_vision.pt / driving_policy.pt (verified bit-identical + differentiable)
python integrations/openpilot/avsec/trace_models.py
```

The `.pt` files land in `integrations/openpilot/white_box/models/` (git-ignored) and are loaded by
the framework's `nurec-experiment` container with plain `torch.jit.load`.

## Run it

```bash
# openpilot driving a clean NuRec closed loop (no attack)
avsec run configs/runs/nurec_openpilot_clean.yaml --gpu <N>

# white-box lane-shift attack: clean vs attacked, compared by ego-trajectory deviation
avsec run configs/runs/nurec_openpilot_lane.yaml --gpu <N>
```

The lane run reports `DrivingMetrics` and `TrajectoryDeviation` (how far the attacked ego departs
from its clean path, in meters) — the standard framework outputs.

### Result (scene `023b7fcc`, 20-step segment)

The white-box road patch — optimised on openpilot's real deployed vision model — pushes the real
openpilot's driven trajectory off its clean path:

| metric | value |
|--------|-------|
| `TrajectoryDeviation.final_deviation` | **1.06 m** |
| `TrajectoryDeviation.max_deviation` | 1.06 m |
| `TrajectoryDeviation.mean_deviation` | 0.36 m |
| cruise speed (clean vs white) | identical (4.47 m/s) — a pure steering attack |

The 1.06 m final lateral departure exceeds the 0.735 m highway lane-departure criterion (DRP, Sato
et al.), i.e. the patch steers openpilot out of its lane while the ego holds speed.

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
| `trace_models.py` | offline ONNX → TorchScript conversion |
| `attack/attack.py` | `LaneShiftAttack`: segment selection + lifecycle |
| `attack/offline.py` | white-box PGD on the vision model's lane outputs (framework `PGD`) |
| `attack/online.py` | composite the optimised patch into the camera frame each decision |

## Honest caveats

- **Camera-space patch.** The patch is a persistent image-region perturbation (optimised on the
  segment's first frame). A physically-rendered 3D road patch (perspective-correct as the ego moves,
  via a NuRec world insertion) is the natural stronger extension.
- **Longitudinal hold.** The ego cruises at the scene speed while openpilot steers; the attack targets
  the lateral (steering) path, matching the lane-keeping attack literature.
