#!/usr/bin/env python3
"""Fidelity gate for the differentiable preprocessing (runs in the torch env, e.g. avsec311).

Compares `preprocess.rgb_to_model_input` against what the REAL openpilot warp kernel produced for
the same frame (dumped by `eval_real.py --warp-ref`): the `(1,12,128,256)` model inputs for the
road and wide cameras. Also runs the vision surrogate on the torch-built input and reports how
closely its lane-line output matches the real `modelV2` lane lines on the same frame.

This is the guard that the optimize-on-surrogate attack is faithful to evaluate-on-real: if the
preprocessing drifts from the real kernel, the attack should not be trusted and must not run.

Usage:
    python fidelity_warp.py --data <dir>     # dir with road.npy, wide.npy, clean/*.npy, clean/model_out.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))  # white_box/ for vision_surrogate

from preprocess import rgb_to_model_input  # noqa: E402
from vision_surrogate import load_vision_surrogate, load_output_slices  # noqa: E402

WARP_THRESH = 2.0  # mean abs difference (in 0..255 units); dominated by YUV rounding + NN ties


def _cmp(name: str, mine: np.ndarray, real: np.ndarray) -> float:
    mad = float(np.abs(mine - real).mean())
    exact = float((np.round(mine) == real).mean())
    print(f"  {name}: mean_abs_diff={mad:.4f}  exact-match={exact*100:.1f}%  "
          f"mine[min,max]=[{mine.min():.0f},{mine.max():.0f}] real=[{real.min()},{real.max()}]")
    return mad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--onnx", default=str(HERE.parent / "models" / "driving_vision.onnx"))
    ap.add_argument("--meta", default=str(HERE.parent / "models" / "driving_vision_metadata.pkl"))
    args = ap.parse_args()
    data = Path(args.data)

    road = np.load(data / "road.npy")
    wide = np.load(data / "wide.npy")
    t_main = torch.from_numpy(np.load(data / "clean" / "transform_main.npy"))
    t_extra = torch.from_numpy(np.load(data / "clean" / "transform_extra.npy"))
    real_img = np.load(data / "clean" / "real_img.npy")[0]       # (12,128,256)
    real_big = np.load(data / "clean" / "real_big_img.npy")[0]

    road_t = torch.from_numpy(road.astype(np.float32))
    wide_t = torch.from_numpy(wide.astype(np.float32))
    model = load_vision_surrogate(args.onnx)
    slices = load_output_slices(args.meta)
    my_img_t = rgb_to_model_input(road_t, t_main)
    my_big_t = rgb_to_model_input(wide_t, t_extra)

    print("[fidelity] torch preprocessing vs REAL warp kernel (model input):")
    mad_img = _cmp("road img ", my_img_t[0].numpy(), real_img)
    mad_big = _cmp("wide big ", my_big_t[0].numpy(), real_big)

    # Strongest check: the surrogate on the torch-built input vs modeld's OWN raw vision output
    # (dumped with SEND_RAW_PRED). This verifies the whole RGB->surrogate chain reproduces what the
    # deployed model actually computes in this harness.
    raw_ok = True
    raw_path = data / "clean" / "raw_pred.npy"
    if raw_path.exists():
        with torch.no_grad():
            out = model(my_img_t, my_big_t)[0].numpy()
        modeld_raw = np.load(raw_path)[: out.shape[0]]
        mad_raw = float(np.abs(out - modeld_raw).mean())
        pl = slices["lane_lines_prob"]
        print("[fidelity] surrogate vs modeld raw vision output:")
        print(f"  raw mean_abs_diff={mad_raw:.4f}")
        print(f"  surrogate lane_lines_prob={np.round(out[pl],3)}")
        print(f"  modeld    lane_lines_prob={np.round(modeld_raw[pl],3)}")
        raw_ok = mad_raw < 1.0

    ok = mad_img < WARP_THRESH and mad_big < WARP_THRESH and raw_ok
    print(f"\nFIDELITY_WARP: {'PASS' if ok else 'FAIL'} "
          f"(road={mad_img:.3f}, wide={mad_big:.3f}, threshold {WARP_THRESH})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
