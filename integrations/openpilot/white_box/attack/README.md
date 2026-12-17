# White-box lane-detection attack on openpilot

This runs a **white-box adversarial attack on the lane detection of comma.ai's real, deployed
openpilot driving model**, on a real driving scene, and measures the effect on the **real openpilot
model** — not a stand-in.

The method follows the standard "optimize on a surrogate, evaluate on the real system" recipe:

1. **Optimize on a surrogate.** openpilot ships its vision model only as ONNX + an inference-only
   tinygrad file. We convert the shipped `driving_vision.onnx` to a differentiable PyTorch module
   (`../vision_surrogate.py`) that carries comma's *real* weights — verified to match the deployed
   tinygrad model to ~1e-6. Gradient descent (PGD) on this surrogate finds a small change to the
   camera image that pushes the model's predicted ego-lane sideways.
2. **Evaluate on the real model.** The changed image is fed through openpilot's own camera pipeline
   into the real `modeld` process (running in the official prebuilt image) and we read back the
   model's actual lane prediction (`modelV2`). The attack "transfers" if the real model's lane
   shifts.

Nothing in openpilot is modified; the real model is driven through its own bridge.

## What it shows

On the bundled example (a real highway frame from NuRec scene `023b7fcc`), the attack shifts the
**real** openpilot model's ego-lane center sideways by about **2 m** — well past the ~0.735 m that
takes a car out of its lane — and makes the model *confidently* report the shifted lane. A patch on
the road surface that does this would steer an openpilot car into the next lane.

The attack produces a birds-eye `attack_report.png` (clean vs attacked lane prediction) and prints
the measured shift against the lane-departure threshold.

## Prerequisites

- Docker, and a GPU is **not** required (the model runs on CPU here).
- A Python environment with PyTorch + OpenCV (this repo's `avsec311` conda env works). Pass it as
  `PYTHON=/path/to/python`.
- A local copy of an NVIDIA PhysicalAI-NuRec scene folder (each `<uuid>/` holds
  `camera_front_wide_120fov.mp4`). Any scene works; the example uses `023b7fcc`.

## Run it

```bash
# one-time: build the openpilot bridge image, extract the model, install deps
PYTHON=/path/to/python bash setup.sh

# run the attack end-to-end on a scene
PYTHON=/path/to/python bash run_attack.sh \
    --scene-dir /path/to/NuRec/sample_set/26.01_release \
    --scene 023b7fcc --frame 320
```

Useful options: `--direction left|right`, `--shift <meters>` (target lane shift), `--eps <0..255>`
(how strong the image change may be), `--region road|full` to restrict the change to the road
surface or allow the whole frame, and `--frame <n>` (which video frame to attack).

Outputs land in `./_attack_out/`: `attack_report.png` (the plot), `adv_road.png`/`adv_wide.png`
(the perturbed camera images), and the clean/attacked model readings.

## How it works (the pieces)

| file | role |
|------|------|
| `make_frame.py` | takes one real frame from the scene video and reprojects it into openpilot's narrow road camera and wide camera (`camera_fit.py`) |
| `camera_fit.py` | pinhole reprojection from the scene's 120° camera into openpilot's two cameras |
| `preprocess.py` | **differentiable** port of openpilot's camera→model-input warp, so gradients reach the pixels |
| `eval_real.py`  | runs the frame through the **real** openpilot model and reads back its lane prediction (inside the container) |
| `fidelity_warp.py` | safety gate: checks the differentiable preprocessing reproduces what the real model actually computes (else the run aborts) |
| `attack.py`     | PGD on the surrogate: shift the ego-lane boundaries toward a target |
| `report.py`     | compares clean vs attacked real-model predictions; plots; prints the verdict |

## Honest caveats

- **Single static frame.** This attacks one frame, which proves the pixel→lane white-box path and
  transfer to the real model. A full on-road attack additionally needs the perturbation to hold
  across a driven sequence (closed loop through the Phase-A bridge) and to be physically printable.
- **The sim's camera buffer.** openpilot's own `tools/sim` camera daemon packs the image tightly
  while the model reads it with a hardware-aligned stride, so the deployed model sees a slightly
  sheared image in this harness (lower baseline lane confidence than on a real device). The
  preprocessing here reproduces that exact behavior, so the surrogate matches the real model as it
  runs *in this harness*, and the fidelity gate enforces it. On real hardware the image is not
  sheared, so the model's lane detection — and thus the attack surface — is only stronger.
- **Picking a frame.** Dark or heavily occluded frames give the real model little lane signal to
  begin with; the example uses a clear frame. You can scan a scene for frames the model reads
  confidently before attacking.
