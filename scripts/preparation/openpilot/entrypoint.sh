#!/usr/bin/env bash
# Boot openpilot headless inside the container, then run the given command (default: smoke test).
#
# - CI=1 makes launch_openpilot.sh block the GUI/logging daemons for a headless run.
# - xvfb-run supplies a virtual X server: manager preimports every process module (including the
#   raylib-based UI) ignoring BLOCK, and that import initializes GLFW, which hangs without a
#   display. With a virtual display the preimport completes and manager spawns modeld/card/etc.
# - camerad is blocked (by launch_openpilot.sh) so our bridge owns the VisionIPC "camerad" stream.
set -e
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export CI=1

cd /home/batman/openpilot
xvfb-run -a bash tools/sim/launch_openpilot.sh > /tmp/op_manager.log 2>&1 &

exec "$@"
