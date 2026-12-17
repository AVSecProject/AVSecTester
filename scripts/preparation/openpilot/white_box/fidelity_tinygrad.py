"""Fidelity check, tinygrad side: run the REAL deployed vision model on the probe fidelity_torch.py
saved, and compare raw outputs. Runs INSIDE the openpilot container.

  docker run --rm -e DEV=CPU \
    -v <io_dir>:/io -v $PWD/fidelity_tinygrad.py:/f.py:ro \
    --entrypoint bash ghcr.io/commaai/openpilot-prebuilt:<sha> \
    -lc 'cd /home/batman/openpilot && python3 /f.py'

DEV=CPU matches modeld's PC path so the tinygrad pickle retargets to CPU (same device as the probe).
"""
import pickle
from pathlib import Path

import numpy as np
from tinygrad.tensor import Tensor
from openpilot.selfdrive.modeld.external_pickle import load_external_pickle

MODELS = Path("selfdrive/modeld/models")
IO = Path("/io")

vision_run = load_external_pickle(MODELS / "driving_vision_tinygrad.pkl")
img = np.load(IO / "probe_img.npy").astype(np.uint8)
big = np.load(IO / "probe_big_img.npy").astype(np.uint8)

out = vision_run(img=Tensor(img), big_img=Tensor(big)).contiguous().realize().uop.base.buffer.numpy().flatten()
torch_out = np.load(IO / "torch_out.npy").flatten()
slices = pickle.load(open(MODELS / "driving_vision_metadata.pkl", "rb"))["output_slices"]


def cmp(name, a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    maxabs = float(np.max(np.abs(a - b)))
    rel = maxabs / (float(np.max(np.abs(b))) + 1e-9)
    print(f"{name:16s} max_abs={maxabs:.4e} mean_abs={float(np.mean(np.abs(a-b))):.4e} rel_to_peak={rel:.4e}")
    return rel


print("comparing torch surrogate vs real tinygrad model on identical input:")
rel_full = cmp("full(1576)", torch_out, out)
cmp("lane_lines", torch_out[slices["lane_lines"]], out[slices["lane_lines"]])
cmp("lane_lines_prob", torch_out[slices["lane_lines_prob"]], out[slices["lane_lines_prob"]])
print("FIDELITY:", "PASS" if rel_full < 1e-3 else "FAIL", f"(rel_to_peak={rel_full:.2e}, threshold 1e-3)")
