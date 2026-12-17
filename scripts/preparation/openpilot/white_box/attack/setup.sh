#!/usr/bin/env bash
# One-time setup for the openpilot white-box lane attack.
#
#   1. builds the Phase-A openpilot bridge image (from the pinned prebuilt)
#   2. extracts the real driving_vision model from that image
#   3. installs the torch-side deps (onnx2torch) into your torch env
#
# Env knobs (all optional):
#   PYTHON     python of a torch env with torch+cv2 (default: python3)
#   OP_IMAGE   bridge image tag (default: avsec/openpilot-bridge:phaseA)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPDIR="$(cd "$HERE/../.." && pwd)"                 # integrations/openpilot
PYTHON="${PYTHON:-python3}"
OP_IMAGE="${OP_IMAGE:-avsec/openpilot-bridge:phaseA}"

echo "== 1. build bridge image $OP_IMAGE (Phase A) =="
if ! docker image inspect "$OP_IMAGE" >/dev/null 2>&1; then
  docker build -t "$OP_IMAGE" "$OPDIR"
else
  echo "   already present; skipping (delete it to rebuild)."
fi
chmod +x "$OPDIR/entrypoint.sh"

echo "== 2. extract driving_vision model from the image =="
bash "$HERE/../extract_model.sh" "$HERE/../models"

echo "== 3. install torch-side deps into: $PYTHON =="
# onnx>=1.18 pulls numpy>=2, which breaks torch 2.1 -> pin onnx<1.18
"$PYTHON" -m pip install -q onnx2torch "onnx<1.18"

echo
echo "Setup done. Run the attack with:"
echo "  PYTHON=$PYTHON bash $HERE/run_attack.sh --scene-dir <NuRec sample_set/26.01_release> --scene 023b7fcc"
