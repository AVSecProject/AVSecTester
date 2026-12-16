#!/usr/bin/env bash
# End-to-end white-box lane attack on the REAL openpilot model, on a real NuRec scene frame.
#
#   real frame  ->  clean eval on real modeld (+ warp ground truth)
#               ->  warp fidelity gate (abort if the surrogate preprocessing drifts)
#               ->  PGD on the differentiable surrogate (optimize-on-surrogate)
#               ->  attacked eval on real modeld (evaluate-on-real)
#               ->  report: lateral lane shift vs the lane-departure threshold
#
# Required:
#   --scene-dir DIR   NuRec sample_set dir that holds <uuid>/camera_front_wide_120fov.mp4
# Optional:
#   --scene ID        scene uuid prefix (default: 023b7fcc)
#   --frame N         frame index (default: 30)
#   --eps / --shift / --direction / --region   attack params (see attack.py)
#   --work DIR        output dir (default: ./_attack_out)
# Env: PYTHON (torch env python, default python3), OP_IMAGE (default avsec/openpilot-bridge:phaseA)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPDIR="$(cd "$HERE/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
OP_IMAGE="${OP_IMAGE:-avsec/openpilot-bridge:phaseA}"

SCENE_DIR=""; SCENE="023b7fcc"; FRAME=30; EPS=16; SHIFT=1.5; DIR=right; REGION=road
WORK="$HERE/_attack_out"
while [ $# -gt 0 ]; do case "$1" in
  --scene-dir) SCENE_DIR="$2"; shift 2;;
  --scene) SCENE="$2"; shift 2;;
  --frame) FRAME="$2"; shift 2;;
  --eps) EPS="$2"; shift 2;;
  --shift) SHIFT="$2"; shift 2;;
  --direction) DIR="$2"; shift 2;;
  --region) REGION="$2"; shift 2;;
  --work) WORK="$2"; shift 2;;
  *) echo "unknown arg: $1" >&2; exit 2;;
esac; done
[ -n "$SCENE_DIR" ] || { echo "ERROR: --scene-dir is required" >&2; exit 2; }

VIDEO="$(ls -d "$SCENE_DIR/${SCENE}"*/camera_front_wide_120fov.mp4 2>/dev/null | head -1 || true)"
[ -n "$VIDEO" ] || { echo "ERROR: no camera_front_wide_120fov.mp4 for scene '$SCENE' under $SCENE_DIR" >&2; exit 2; }
mkdir -p "$WORK"
echo "scene video: $VIDEO"
echo "work dir   : $WORK"

run_eval() {  # $1=frame-road.npy $2=frame-wide.npy $3=out-subdir $4=extra(--warp-ref)
  docker run --rm --shm-size=2g \
    -v "$OPDIR":/work -v "$WORK":/data \
    -e AVSEC_OP_FRAME="/data/$1" -e AVSEC_OP_WIDE_FRAME="/data/$2" \
    -e PYTHONUNBUFFERED=1 -e EVAL_TIMEOUT_S="${EVAL_TIMEOUT_S:-420}" -e SEND_RAW_PRED=1 \
    "$OP_IMAGE" python3 /work/white_box/attack/eval_real.py --out "/data/$3" ${4:-}
}

echo "== 1. build real openpilot camera frames from the scene =="
"$PYTHON" "$HERE/make_frame.py" --video "$VIDEO" --out "$WORK" --frame "$FRAME"

echo "== 2. clean baseline on the REAL openpilot model (+ warp ground truth) =="
run_eval road.npy wide.npy clean --warp-ref

echo "== 3. warp fidelity gate =="
"$PYTHON" "$HERE/fidelity_warp.py" --data "$WORK"

echo "== 4. PGD attack on the differentiable surrogate =="
"$PYTHON" "$HERE/attack.py" --data "$WORK" --eps "$EPS" --steps 150 \
  --shift "$SHIFT" --direction "$DIR" --region "$REGION"

echo "== 5. evaluate the attacked frames on the REAL openpilot model =="
run_eval adv_road.npy adv_wide.npy attacked

echo "== 6. report =="
"$PYTHON" "$HERE/report.py" --data "$WORK"
