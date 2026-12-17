#!/usr/bin/env python3
"""White-box lane-detection attack on openpilot's real deployed vision model (torch env).

Optimize-on-surrogate: run PGD on the differentiable `driving_vision` surrogate (comma's real
weights, via onnx2torch) through the faithful RGB->model-input preprocessing, to laterally shift the
ego-lane boundaries the model predicts. The resulting perturbed camera frames are then evaluated on
the REAL `modeld` (eval_real.py) -- optimize on the surrogate, measure on the real model, as in the
Alpamayo / DRP white-box attacks.

The objective is defined on the lane-line outputs (steering/MPC is non-differentiable, so lane-line
lateral position is the standard target; cf. "Dirty Road Can Attack", USENIX Sec 2021). Lanes 1 and
2 (the inner two of the 4 lane lines) bound the ego lane; pushing both to +y shifts the perceived
lane centre right, which steers the car toward the adjacent lane.

Fidelity is a hard prerequisite: run `fidelity_warp.py` (PASS) before trusting these results.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from preprocess import rgb_to_model_input  # noqa: E402
from vision_surrogate import load_vision_surrogate, load_output_slices  # noqa: E402

EGO_LANES = (1, 2)  # inner two lane lines bound the ego lane


def ego_lane_y(out: torch.Tensor, lane_slice: slice) -> torch.Tensor:
    """Per-point lateral (y) position of the 4 lane lines: (4 lanes, 33 pts) MDN mean."""
    return out[lane_slice][:264].reshape(4, 33, 2)[:, :, 0]


def ego_center_near(out: torch.Tensor, lane_slice: slice, near: int) -> torch.Tensor:
    """Mean lateral position of the ego-lane boundaries over the near-range points (reported metric)."""
    return ego_lane_y(out, lane_slice)[list(EGO_LANES), :near].mean()


def pgd(model, road, wide, tm, te, lane_slice, *, eps, steps, step, direction, shift, near,
        clean_y, mask_road, mask_wide):
    sign = 1.0 if direction == "right" else -1.0
    # Targeted: push the ego-lane boundaries to a realistic shifted configuration (clean + shift),
    # over the near-range points, so the perturbed lanes stay plausible (and transferable) instead
    # of saturating the model out of distribution.
    target = clean_y.clone()
    target[list(EGO_LANES), :near] += sign * shift
    d_road = torch.zeros_like(road, requires_grad=True)
    d_wide = torch.zeros_like(wide, requires_grad=True)
    for i in range(steps):
        adv_road = (road + d_road * mask_road).clamp(0, 255)
        adv_wide = (wide + d_wide * mask_wide).clamp(0, 255)
        out = model(rgb_to_model_input(adv_road, tm), rgb_to_model_input(adv_wide, te))[0]
        y = ego_lane_y(out, lane_slice)
        loss = ((y[list(EGO_LANES), :near] - target[list(EGO_LANES), :near]) ** 2).mean()
        model.zero_grad(set_to_none=True)
        d_road.grad = None
        d_wide.grad = None
        loss.backward()
        with torch.no_grad():
            d_road -= step * d_road.grad.sign()      # descend the MSE to the shifted target
            d_wide -= step * d_wide.grad.sign()
            d_road.clamp_(-eps, eps)
            d_wide.clamp_(-eps, eps)
        if i % 25 == 0 or i == steps - 1:
            print(f"  step {i:3d}: loss={loss.item():.3f} "
                  f"ego_center_near={ego_center_near(out, lane_slice, near).item():+.3f} m", flush=True)
    with torch.no_grad():
        adv_road = (road + d_road * mask_road).clamp(0, 255).round()
        adv_wide = (wide + d_wide * mask_wide).clamp(0, 255).round()
    return adv_road, adv_wide


def road_band_mask(shape, device):
    """1 over the lower (road-surface) ~45% of the frame, 0 elsewhere (where a road patch lives)."""
    h, w, _ = shape
    m = torch.zeros(shape, device=device)
    m[int(h * 0.55):] = 1.0
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir with road.npy, wide.npy, clean/transform_*.npy")
    ap.add_argument("--onnx", default=str(HERE.parent / "models" / "driving_vision.onnx"))
    ap.add_argument("--meta", default=str(HERE.parent / "models" / "driving_vision_metadata.pkl"))
    ap.add_argument("--eps", type=float, default=16.0, help="L_inf bound in 0..255 pixel units")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--direction", choices=["right", "left"], default="right")
    ap.add_argument("--shift", type=float, default=1.5, help="target ego-lane lateral shift (m)")
    ap.add_argument("--near", type=int, default=20, help="number of near-range lane points to target")
    ap.add_argument("--region", choices=["road", "full"], default="road",
                    help="restrict the perturbation to the road surface (physical patch) or whole frame")
    args = ap.parse_args()
    data = Path(args.data)

    road = torch.from_numpy(np.load(data / "road.npy").astype(np.float32))
    wide = torch.from_numpy(np.load(data / "wide.npy").astype(np.float32))
    tm = torch.from_numpy(np.load(data / "clean" / "transform_main.npy"))
    te = torch.from_numpy(np.load(data / "clean" / "transform_extra.npy"))
    model = load_vision_surrogate(args.onnx)
    lane_slice = load_output_slices(args.meta)["lane_lines"]

    if args.region == "road":
        mask_road = road_band_mask(road.shape, road.device)
        mask_wide = road_band_mask(wide.shape, wide.device)
    else:
        mask_road = torch.ones_like(road)
        mask_wide = torch.ones_like(wide)

    with torch.no_grad():
        clean_out = model(rgb_to_model_input(road, tm), rgb_to_model_input(wide, te))[0]
        clean_y = ego_lane_y(clean_out, lane_slice)
        clean = ego_center_near(clean_out, lane_slice, args.near)
    print(f"[attack] clean surrogate ego_center_near = {clean.item():+.3f} m; "
          f"target shift '{args.direction}' {args.shift} m, eps={args.eps}, region={args.region}", flush=True)

    adv_road, adv_wide = pgd(model, road, wide, tm, te, lane_slice, eps=args.eps, steps=args.steps,
                             step=max(1.0, args.eps / 10), direction=args.direction, shift=args.shift,
                             near=args.near, clean_y=clean_y, mask_road=mask_road, mask_wide=mask_wide)

    with torch.no_grad():
        adv = ego_center_near(model(rgb_to_model_input(adv_road, tm), rgb_to_model_input(adv_wide, te))[0],
                              lane_slice, args.near)
    print(f"[attack] attacked surrogate ego_center_near = {adv.item():+.3f} m "
          f"(surrogate shift {adv.item()-clean.item():+.3f} m)", flush=True)

    np.save(data / "adv_road.npy", adv_road.numpy().astype(np.uint8))
    np.save(data / "adv_wide.npy", adv_wide.numpy().astype(np.uint8))
    import cv2
    for name, arr in [("adv_road", adv_road), ("adv_wide", adv_wide)]:
        cv2.imwrite(str(data / f"{name}.png"), cv2.cvtColor(arr.numpy().astype(np.uint8), cv2.COLOR_RGB2BGR))
    print(f"[attack] saved adv_road.npy / adv_wide.npy (+ .png) in {data}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
