"""Fidelity check, torch side: load the surrogate, run a fixed probe, save inputs + raw output.
Then run fidelity_tinygrad.py INSIDE the openpilot container (mounting the same --io dir) to compare
against the real deployed model.

Run: conda run -n avsec311 python -I fidelity_torch.py --models ./models --io ./_fidelity
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vision_surrogate import load_vision_surrogate, load_output_slices  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="./models", help="dir with driving_vision.onnx + metadata")
    ap.add_argument("--io", default="./_fidelity", help="shared dir for probe + outputs")
    args = ap.parse_args()
    os.makedirs(args.io, exist_ok=True)

    tm = load_vision_surrogate(f"{args.models}/driving_vision.onnx")
    slices = load_output_slices(f"{args.models}/driving_vision_metadata.pkl")

    rng = np.random.default_rng(0)
    probe = {name: rng.integers(0, 255, size=(1, 12, 128, 256)).astype(np.float32)
             for name in ("img", "big_img")}
    for name, arr in probe.items():
        np.save(f"{args.io}/probe_{name}.npy", arr)

    with torch.no_grad():
        out = tm(torch.from_numpy(probe["img"]), torch.from_numpy(probe["big_img"]))
    out_np = out.detach().cpu().numpy().flatten()
    np.save(f"{args.io}/torch_out.npy", out_np)
    ll = slices["lane_lines"]
    print("torch surrogate OK; output", out_np.shape, "lane_lines[:4]", out_np[ll][:4])
    print(f"saved probe + torch_out to {args.io}; now run fidelity_tinygrad.py in the container")


if __name__ == "__main__":
    main()
