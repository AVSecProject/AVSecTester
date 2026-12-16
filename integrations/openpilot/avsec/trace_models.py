"""Offline: convert openpilot's shipped ONNX driving models to portable TorchScript `.pt` files.

The framework's `nurec-experiment` container runs the closed loop with plain torch but without
onnx2torch. So we convert `driving_vision.onnx` + `driving_policy.onnx` to torch here (in an env
that has onnx2torch, e.g. conda `avsec311`) and `torch.jit.trace` them to `.pt`. The container then
`torch.jit.load`s them -- differentiable (verified: autograd flows) and bit-identical across torch
versions (traced on 2.1, loaded on 2.8 with max_abs_diff 0.0). No onnx2torch dependency is added to
the framework image.

The graphs run at fixed input shapes, so tracing is exact; this script additionally checks the
traced module against the eager module on a *fresh* random input and refuses to write on drift.

    python integrations/openpilot/avsec/trace_models.py \
        --onnx-dir integrations/openpilot/white_box/models \
        --out-dir  integrations/openpilot/white_box/models
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import torch

HERE = Path(__file__).resolve().parent
# reuse the audited onnx2torch conversion (shims + version back-fill) from the white_box surrogate
sys.path.insert(0, str(HERE.parent / "white_box"))
import vision_surrogate as vs  # noqa: E402

TOL = 1e-4


def _convert(onnx_path: Path):
    vs._register_shims()
    model = onnx.load(str(onnx_path))
    vs._backfill_versions(model)
    return vs.convert(model).to(torch.float32).eval()


def _trace_and_check(net, example, fresh, name: str):
    traced = torch.jit.trace(net, example, check_trace=False)
    with torch.no_grad():
        eager = net(*fresh).numpy()
        got = traced(*fresh).numpy()
    diff = float(np.max(np.abs(eager - got)))
    print(f"{name}: traced vs eager on a fresh input max_abs_diff={diff:.3e}", flush=True)
    if diff > TOL:
        raise SystemExit(f"{name} trace does not generalize (diff {diff} > {TOL})")
    return traced


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx-dir", default=str(HERE.parent / "white_box" / "models"))
    ap.add_argument("--out-dir", default=str(HERE.parent / "white_box" / "models"))
    args = ap.parse_args()
    onnx_dir, out_dir = Path(args.onnx_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    vision = _convert(onnx_dir / "driving_vision.onnx")
    ex = (torch.rand(1, 12, 128, 256) * 255, torch.rand(1, 12, 128, 256) * 255)
    fresh = (torch.rand(1, 12, 128, 256) * 255, torch.rand(1, 12, 128, 256) * 255)
    _trace_and_check(vision, ex, fresh, "vision").save(str(out_dir / "driving_vision.pt"))

    policy = _convert(onnx_dir / "driving_policy.onnx")
    ex = (torch.randn(1, 25, 8) * 0.1, torch.tensor([[1.0, 0.0]]), torch.randn(1, 25, 512))
    fresh = (torch.randn(1, 25, 8) * 0.1, torch.tensor([[0.0, 1.0]]), torch.randn(1, 25, 512))
    _trace_and_check(policy, ex, fresh, "policy").save(str(out_dir / "driving_policy.pt"))

    print(f"wrote driving_vision.pt and driving_policy.pt to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
