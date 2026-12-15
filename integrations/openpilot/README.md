# openpilot bridge (Phase A)

This directory packages comma.ai's [openpilot](https://github.com/commaai/openpilot) as a driving
system AVSecTester can feed. It layers a thin bridge onto openpilot's **official prebuilt image**
and adds the two steps that image needs to run headless. **openpilot itself is not modified** — the
bridge reuses openpilot's own simulator machinery.

## What's here

- `avsec_op_bridge/external_world.py` — a `World` (openpilot's own camera/state contract) whose
  camera frames and ego speed are supplied from outside. `set_frame()` / `set_speed()` are the
  seams AVSecTester will drive from CARLA or NuRec. Phase A feeds a static synthetic frame.
- `avsec_op_bridge/external_bridge.py` — a `SimulatorBridge` subclass that swaps in that world.
  Everything else (the simulated CAN car, IMU/GPS/camera senders, actuator read-back) is
  openpilot's unmodified code.
- `smoke_test.py` — starts the bridge and waits for openpilot to publish a `modelV2` planned
  trajectory, printing it. It also reports openpilot's `managerState` so you can see which
  processes come up.
- `provision_build_json.py` — writes the `build.json` openpilot's manager requires at boot (the
  prebuilt image ships without it).
- `entrypoint.sh`, `Dockerfile` — build an image `FROM` the pinned prebuilt with the bridge and
  provisioning baked in.

## Why the two provisioning steps

The prebuilt image is complete (compiled manager + modeld, the driving model, the sim injection
code), but two things are needed to boot it headless:

1. **`build.json`** — manager reads build metadata at startup; without it (and without a `.git`
   folder) it exits with "invalid build metadata". `provision_build_json.py` writes a truthful one
   (the commit is the base image tag).
2. **A virtual display** — manager *preimports* every process module before spawning, and importing
   the raylib-based UI initializes GLFW, which hangs with no display. `entrypoint.sh` runs the
   launch under `xvfb-run` (already in the base image), so preimport completes and manager spawns
   `modeld`, `card`, `calibrationd`, etc.

## Run the smoke test

```bash
docker build -t avsec/openpilot-bridge:phaseA integrations/openpilot
docker run --rm --shm-size=2g -e SMOKE_TIMEOUT_S=240 avsec/openpilot-bridge:phaseA
```

A pass prints a line like:

```
[smoke] GOT modelV2 after 5.3s: frameId=101 n_points=33 x[:5]=[0.0, 0.08, 0.32, 0.72, 1.28] ...
```

`--shm-size=2g` is required: openpilot's camera transport (VisionIPC) uses `/dev/shm`, and the
Docker default (64 MB) is too small for the 1928×1208 buffers. The run uses CPU for the model (as
openpilot's own CI does); add `--gpus` if you want to try the GPU backend.

## Status

Phase A is a feasibility proof: a synthetic frame in, a real openpilot trajectory out. It does not
yet connect to AVSecTester. The next phases wire `set_frame()`/`set_speed()` to a network service so
CARLA and NuRec frames drive openpilot, and expose the planned path / actuators back as an
`OpenpilotAVStack`. See `docs/development/openpilot-integration.md` for the full design.
