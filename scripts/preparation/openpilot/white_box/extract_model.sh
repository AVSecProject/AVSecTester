#!/usr/bin/env bash
# Extract openpilot's driving-model artifacts from the pinned prebuilt image into a local dir
# (git-ignored). The torch surrogate needs driving_vision.onnx + driving_policy.onnx and their
# metadata; the tinygrad pkls stay in the image (the fidelity cross-check runs there).
# Usage: ./extract_model.sh [dest_dir]
set -e
IMG="ghcr.io/commaai/openpilot-prebuilt:90a9ef277c3253d8f2ffe77ffb824231411a8dda"
DEST="${1:-$(cd "$(dirname "$0")" && pwd)/models}"
mkdir -p "$DEST"
docker run --rm -v "$DEST":/out --entrypoint bash "$IMG" -lc '
  cd /home/batman/openpilot/selfdrive/modeld/models
  cp driving_vision.onnx driving_vision_metadata.pkl /out/
  cp driving_policy.onnx driving_policy_metadata.pkl /out/
'
echo "extracted to $DEST:"
ls -la "$DEST"
