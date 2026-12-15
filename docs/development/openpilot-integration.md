# Integrating openpilot as an AVStack

Status: design for review (no code yet). This scopes adding comma.ai's
[openpilot](https://github.com/commaai/openpilot) as a driving system behind the AVStack
interface, runnable in Docker, and driven by the NuRec and CARLA simulators the framework
already provides. It is written from reading openpilot `master` and the AVSecTester seam; file
and message names are quoted so they can be re-checked (openpilot changes quickly).

## What openpilot is, in the terms this framework needs

openpilot is not a single model you call once per decision. It is a **streaming, stateful stack
of processes** supervised by `system/manager/manager.py`, communicating over three channels:

- **cereal** (capnp messages) over **msgq** (the `msgq_repo` submodule; ZMQ-style local
  transport) — carries car state, model output, controls.
- **VisionIPC** (`msgq.visionipc`, shared memory) — carries camera frames.

The pieces relevant to us:

- **camerad** publishes camera frames into VisionIPC. In simulation this is replaced by a
  feeder — see `tools/sim/lib/camerad.py`, which creates `VisionIpcServer("camerad")`, allocates
  `VISION_STREAM_NARROW_ROAD` (and wide) buffers at **1928×1208**, and sends **NV12** frames
  (`rgb_to_nv12`, BT.601), plus `narrowRoadCameraState` / `wideRoadCameraState` cereal messages.
- **modeld** (`selfdrive/modeld/modeld.py`) consumes the two camera buffers (`img`, `big_img`),
  a warp transform `tfm` (2×3×3, built from camera **intrinsics** + calibration via
  `get_warp_matrix`), and auxiliary inputs (`desire` len 8, `traffic_convention` len 2,
  `action_t`, recurrent state). It runs a **tinygrad**-compiled model (from
  `models/driving_supercombo.onnx`, with per-resolution warp `.pkl`s e.g.
  `big_driving_warp_1928x1208_tinygrad.pkl`) and publishes **`modelV2`**: a `plan` of
  **33 points × 15** (`POSITION` 0:3, `VELOCITY` 3:6, `ACCELERATION` 6:9, euler, orientation
  rate) over `T_IDXS` 0→10 s, plus `laneLines`, `leadsV3`, `meta.desireState`, etc. It also
  publishes `drivingModelData.path` as polynomial coefficients.
- **controlsd / selfdrived** turn the plan into actuators. In simulation the bridge reads
  `carControl.actuators` (`steeringAngleDeg`, `accel`) and `selfdriveState.active` — see
  `tools/sim/bridge/common.py`.

So openpilot naturally offers **two output surfaces**, both of which the AVSecTester `Control`
already supports (`data_types.py`: `trajectory` *or* `throttle`/`steer`/`brake`):

1. **Predicted path → `Control.trajectory`** (`modelV2.position`, 33 points). Directly comparable
   to how `AlpamayoAVStack` returns a planned trajectory, and reuses every existing metric
   (`StopLineMetrics`, the speed profile, `DrivingMetrics`). **Recommended primary.**
2. **Actuators → `Control.throttle`/`steer`/`brake`** (`carControl.actuators`). This is what the
   car actually executes. CARLA accepts actuator commands natively; NuRec's controller follows a
   trajectory, so actuator mode is CARLA-first.

## Running openpilot in Docker

There is **no upstream Dockerfile** on `master` (the tree was restructured; code lives under
`openpilot/`, and the old CARLA sim bridge is gone — only a **MetaDrive** bridge remains). We
build our own image, mirroring the documented build:

- Base **Ubuntu 24.04**, **Python 3.12.13** (`.python-version`), `tools/op.sh setup` then
  `scons -u`; pull LFS model files (`./lfs.py pull`). Headless works (CI uses
  `RAYLIB_BACKEND: headless`). No hard GPU requirement for the default tinygrad CPU/LLVM path;
  a GPU helps.
- Run the stack headless like `tools/sim/launch_openpilot.sh`: `SIMULATION=1`, `NOBOARD=1`,
  `FINGERPRINT=HONDA_CIVIC_2022`, blocking the hardware processes
  (`camerad,loggerd,encoderd,micd,...`), then `manager.py`. Keeping the full manager means
  `calibrationd` supplies the calibration `modeld` needs (see risk below).

This becomes a new Compose service alongside `carla-server` and the NuRec image.

## The integration seam: openpilot as a bridge *service*

**Key constraint:** VisionIPC is **shared memory** and msgq is **local**. The process that feeds
frames must share openpilot's IPC namespace — upstream's `tools/sim` bridge runs *inside* the
openpilot container for exactly this reason. AVSecTester runs in its own container with its own
heavy env, so it cannot speak VisionIPC across the container boundary.

Therefore openpilot is integrated the same way NuRec's renderer already is — **as a network
service** (NRE lives at `127.0.0.1:50051`). Concretely:

```
┌── openpilot container ───────────────────────┐        ┌── AVSecTester (nurec/carla) ──┐
│ manager.py (modeld, controlsd, calibrationd…) │        │ OpenpilotAVStack (thin client)│
│ openpilot-bridge server (TCP/gRPC):           │◀──TCP──▶│  __call__(observation):       │
│   recv frame(s)+ego speed+intrinsics+desire   │ frames │   send camera + ego state     │
│   → VisionIPC/cereal (like tools/sim)         │ ───────│   recv path/actuators         │
│   step openpilot, read modelV2 / carControl   │ result │   → Control(trajectory=…)     │
└───────────────────────────────────────────────┘        └───────────────────────────────┘
```

- The **openpilot-bridge server** is a small program we write *inside* the openpilot container,
  adapted from `tools/sim`: instead of pulling frames from MetaDrive, it receives them over the
  wire from AVSecTester, pushes them into `VisionIpcServer("camerad")` + the CAN/sensor cereal
  messages (`simulated_car.py` publishes wheel speeds for ego speed; `simulated_sensors.py` the
  IMU/GPS), and returns `modelV2.position` (and/or `carControl.actuators`).
- **`OpenpilotAVStack`** (new, under `avsectester/closed_loop/avstacks/implemented/`, registered
  in `type_registry.py`) is a thin client implementing `AVStack.__call__(observation) -> Control`.
  It is **simulator-agnostic**: it only reads `observation.sensor_data[camera]` and
  `observation.ego_speed` — exactly what both NuRec and CARLA already deliver, just like
  `AlpamayoAVStack`.

Because openpilot is **stateful and streaming (~20 Hz, recurrent feature buffer)**, the bridge
keeps openpilot running for the whole rollout and the client feeds frames **in order**; the
rollout cadence must match openpilot's model rate rather than treating each decision as isolated.
This is the biggest behavioural difference from Alpamayo (effectively per-decision).

## NuRec and CARLA

Both simulators plug in unchanged — they already render cameras and expose ego state through
`Observation`. openpilot wants **two** camera streams (narrow "road" + wide), which map well:

| openpilot stream | FOV | NuRec camera | CARLA |
| --- | --- | --- | --- |
| road / narrow | ~40° | `camera_front_tele_30fov` | configure a narrow camera |
| wide road | ~120° | `camera_front_wide_120fov` | configure a 120° camera |

- **CARLA (easiest first target):** cameras are fully configurable, so set resolution/FOV/mount
  to openpilot's reference (1928×1208; road 40°, wide 120°; mount ≈ 1.22 m) and feed exact
  intrinsics. Actuator mode (`Control.steer/throttle/brake`) is available here if wanted.
- **NuRec:** the renderer renders the recorded sensor; we supply that camera's real **intrinsics**
  as openpilot's calibration and resize frames to a supported warp size (`1344×760` or
  `1928×1208`). Trajectory mode (model path) keeps NuRec on its existing controller.

## Risks and open questions

1. **Calibration/warp.** `modeld` only sets the warp `tfm` when `extrinsicsCalibration` and
   `deviceState` are present (else it defaults to zeros → garbage). Running the full manager lets
   `calibrationd` provide it; for determinism we may instead publish a fixed, known calibration
   matching the simulator camera. Must be validated.
2. **Streaming cadence & statefulness.** openpilot's recurrent model expects ordered ~20 Hz
   frames. The bridge must run openpilot continuously across a rollout; AVSecTester's decision
   rate and the frame feed have to line up.
3. **Camera intrinsics match.** The model is sensitive to intrinsics; CARLA can match exactly,
   NuRec must pass true intrinsics through calibration.
4. **Cross-container IPC** forces the service boundary above (cannot VisionIPC across containers).
5. **Model-weight license.** openpilot code is **MIT**; the model weights' license is not stated
   in-repo — confirm before publishing results.
6. **Attack surface (future).** Camera-space perturbations (patches, corruptions) attack openpilot
   black-box out of the box through the same rendering seam. A *white-box* attack (à la the
   Alpamayo PGD) needs the supercombo model in a differentiable runtime (it ships as ONNX /
   tinygrad `.pkl`), which is a separate, larger effort.

## Phased plan

- **A — openpilot image + bridge service.** Build the Docker image, run manager headless, write
  the TCP bridge adapted from `tools/sim`; validate it produces a sane `modelV2` path on a canned
  frame sequence (no AVSecTester yet).
- **B — `OpenpilotAVStack` + CARLA.** Thin client AVStack returning `Control.trajectory` from the
  model path; configure the CARLA camera to openpilot's reference; one clean closed-loop rollout.
- **C — NuRec.** Supply recorded intrinsics as calibration, resize to a supported warp size; one
  clean rollout.
- **D — comparability.** Confirm the existing metrics read openpilot runs; document any
  trajectory-frame differences vs Alpamayo.
- **(future) — attack surface.** Black-box camera attacks first; white-box only if the model is
  put in a differentiable runtime.
