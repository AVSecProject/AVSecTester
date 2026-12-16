# White-box access to openpilot's lane detection

This gives a **differentiable PyTorch model of openpilot's real deployed vision network**, so its
lane-detection outputs can be attacked with gradient methods (PGD, etc.).

## Why it's built this way

openpilot ships its driving model only as ONNX + a compiled tinygrad pickle (inference-only). There
is **no PyTorch source** for the deployed model, and the tinygrad pickle isn't cleanly
differentiable. Community PyTorch reimplementations exist but carry **different weights** (and the
best-known one doesn't even reproduce the lane-line head). So to attack comma's *real* weights, the
only faithful route is to convert the shipped `driving_vision.onnx` to a torch module with
`onnx2torch`. That conversion is verified to match the real deployed (tinygrad) model to ~1e-6
(`fidelity_*`).

Lane detection is a **direct output of the vision model**, straight from pixels — so only
`driving_vision.onnx` is needed (the policy model has no lane outputs):

```
driving_vision.onnx:  img, big_img (1,12,128,256)  ->  outputs[1576] incl.
    lane_lines[117:645]   lane_lines_prob[645:653]   road_edges[653:917]
```

## Setup

```bash
# a torch env; onnx>=1.18 pulls numpy>=2 and breaks torch 2.1, so pin onnx:
conda run -n avsec311 pip install onnx2torch "onnx<1.18"
./extract_model.sh ./models          # copy driving_vision.onnx + metadata out of the image
```

## Verify fidelity (recommended before trusting gradients)

```bash
conda run -n avsec311 python -I fidelity_torch.py --models ./models --io ./_fidelity
IMG=ghcr.io/commaai/openpilot-prebuilt:90a9ef277c3253d8f2ffe77ffb824231411a8dda
docker run --rm -e DEV=CPU -v "$PWD/_fidelity":/io -v "$PWD/fidelity_tinygrad.py":/f.py:ro \
  --entrypoint bash "$IMG" -lc 'cd /home/batman/openpilot && python3 /f.py'
# -> FIDELITY: PASS (rel_to_peak ~1e-6)
```

## Use

```python
import torch
from vision_surrogate import load_vision_surrogate, load_output_slices

model = load_vision_surrogate("models/driving_vision.onnx")      # differentiable torch nn.Module
sl = load_output_slices("models/driving_vision_metadata.pkl")

img = torch.rand(1, 12, 128, 256, requires_grad=True) * 255      # model input (floats in [0,255])
big = torch.rand(1, 12, 128, 256, requires_grad=True) * 255
out = model(img, big)                                            # (1, 1576)
lane_lines = out[:, sl["lane_lines"]]
loss = lane_lines.pow(2).sum()                                   # placeholder objective
loss.backward()                                                  # gradients flow to img/big
```

## Notes & status

- onnx2torch 1.5.15 predates opset 20, so `vision_surrogate.py` registers a few runtime converter
  shims (Gelu; Reshape with `allowzero`; dynamic-axes ReduceMean/ReduceL2; version back-fill). These
  only add to onnx2torch's public registry — onnx2torch is not modified — and the fidelity check
  guards against any semantic drift.
- The model's weights license is unstated by comma; use for research.
- **This provides the differentiable model.** A full lane attack built on it lives in
  [`attack/`](attack/): a differentiable RGB → model-input pipeline (a faithful port of modeld's
  warp), an objective on the lane-line outputs, PGD, and **evaluation on the real `modeld`** through
  the Phase-A bridge (optimize-on-surrogate / evaluate-on-real). On a real NuRec scene frame it
  shifts the real openpilot model's ego-lane center by ~2 m. See `attack/README.md`.
