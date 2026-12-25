#!/usr/bin/env bash
# One-command setup for the openpilot AVStack. Extracts openpilot's shipped driving models from the
# pinned prebuilt image and traces them to portable TorchScript (.pt) the framework container loads.
# Both outputs are git-ignored. Idempotent: re-running is a no-op once the .pt files exist.
#
# Usage:
#   bin/install openpilot            # or run this script directly
#   PYTHON=/path/to/python bin/install openpilot   # interpreter used for tracing (needs onnx2torch)
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
models="$(cd "$here/../../.." && pwd)/models/openpilot"   # shared model home (git-ignored)
mkdir -p "$models"
PY="${PYTHON:-python}"

if [ -f "$models/driving_vision.pt" ] && [ -f "$models/driving_policy.pt" ]; then
  echo "openpilot models already set up in $models (delete them to rebuild)."
  exit 0
fi

echo "[1/2] extracting openpilot driving models from the pinned image (needs Docker) ..."
"$here/white_box/extract_model.sh" "$models"

echo "[2/2] tracing ONNX -> TorchScript (.pt) with '$PY' ..."
if ! "$PY" -c 'import onnx, onnx2torch, torch' 2>/dev/null; then
  echo "error: '$PY' lacks onnx / onnx2torch / torch, which tracing needs." >&2
  echo "       re-run in an env that has them, e.g.:" >&2
  echo "         conda activate avsec311 && bin/install openpilot" >&2
  echo "       or point PYTHON at one: PYTHON=\$(which python) bin/install openpilot" >&2
  exit 1
fi
"$PY" "$here/trace_models.py" --onnx-dir "$models" --out-dir "$models"

echo
echo "done: openpilot AVStack ready. Models in $models (git-ignored)."
echo "run it with:  avsec run configs/runs/nurec_lane_shift_patch_openpilot_2601.yaml"
