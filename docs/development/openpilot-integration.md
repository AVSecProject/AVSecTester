# Integrating openpilot as an AVStack

Status: openpilot is a **first-class AVStack runnable with `avsec run`** — `OpenpilotAVStack`
(`integrations/openpilot/avsec/`) drives the standard NuRec closed loop, and `LaneShiftAttack` is a
white-box lane attack: a real road-surface patch rendered into the scene by NuRec (`InsertObject`),
whose texture is optimised to maximise the lane error of openpilot's planned path. Selection is
decoupled: a **`WindowSelector`** cuts the driving windows into a segment file
(`configs/selection/openpilot_lane.yaml`). The attack objective (which frames to attack, direction,
lookahead) is configured on the attack; the clean **offline** optimiser derives the attack frames
from each window and PGDs the patch; the **online** phase inserts the quad.
On NuRec scene `023b7fcc` the grayscale (road-grime) patch shifts the real deployed openpilot's
planned path **~0.33 m** at the lookahead (a colour-unconstrained patch reaches ~0.54 m but looks
conspicuous) — verified pixel-identical between the offline composite and the deployed render —
while `TrajectoryDeviation` (clean vs attacked) stays small because a lookahead shift is
control-limited over a short rollout. Set up the models once with `bin/install openpilot`; see
`integrations/openpilot/avsec/README.md` and the
[lane-patch example](../examples/openpilot-lane-patch.md). Foundations: Phase-A bridge +
white-box model access
(`integrations/openpilot/white_box/`); both the shipped vision and policy ONNX are traced to torch
and verified to match the deployed tinygrad model to ~1e-6. This scopes adding comma.ai's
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

There are **official prebuilt images on GHCR**, which we should use rather than build from
scratch:

- `ghcr.io/commaai/openpilot-base` — the build/runtime environment only (Ubuntu 24.04 + deps,
  **no source, scons not run**).
- `ghcr.io/commaai/openpilot-prebuilt` — `FROM base` + source `COPY`'d in + **`scons` already
  compiled**. This is the runnable image. Tags are **git commit SHAs of openpilot `master`**;
  `:latest` currently resolves to SHA `90a9ef27…` (commit dated **2026‑02‑23**).

**Caveats that force a version decision.** The image pipeline is effectively frozen: `latest`
has not moved since ~Feb 2026, the `Dockerfile.openpilot[_base]` files were **deleted from
`master`** (CI now builds natively via `tools/op.sh setup` + `system/manager/build.py`), and the
repo was **restructured in June 2026** (everything moved under a nested `openpilot/` dir), so the
Feb‑2026 prebuilt carries the *old flat layout*. MetaDrive is **not** installed in it (commented
out in `pyproject.toml`), and not every model LFS blob is guaranteed present (watch
`big_driving_tinygrad.pkl`). So the choice is:

- **Pin the prebuilt SHA** (e.g. `90a9ef27…`) — fastest start, and a pinned, reproducible
  openpilot version is actually *desirable* for a security benchmark. Downside: ~Feb‑2026
  openpilot, old layout.
- **Build our own image** from a chosen commit (`FROM openpilot-base`, `COPY . && scons`, recover
  the deleted Dockerfiles from git history or script `op.sh setup`) — fresher/current openpilot,
  but we maintain the Dockerfile.

**Verified (Dec 2026) in `openpilot-prebuilt:90a9ef27…`** (4.87 GB): openpilot is compiled
(`system/manager/manager.py`, `selfdrive/modeld/modeld.py`); flat Feb‑2026 layout with the usual
`openpilot/openpilot` import self-symlink; Python 3.12.3. The injection spine
(`tools/sim/lib/{camerad,simulated_car,simulated_sensors}.py`) is present and imports cleanly, as
do `msgq.visionipc.VisionIpcServer`, `cereal.messaging`, and `tinygrad`. The driving-model weights
are real files (not LFS pointers) and already the **split** model — `driving_vision.onnx` +
`driving_policy.onnx` (+ tinygrad `.pkl`s and warp pkls for 1344×760 / 1928×1208). The build
Dockerfiles ship in the image too. **Conclusion:** we layer our bridge on top
(`FROM ghcr.io/commaai/openpilot-prebuilt:<sha>` + bridge server + entrypoint); CARLA and NuRec
feed frames to it over TCP, so nothing simulator-specific lives in the openpilot image.

**Phase A done (Dec 2026):** the live "inject frame → read `modelV2`" end-to-end now runs. A thin
bridge in `integrations/openpilot/` (an `ExternalWorld` + `ExternalBridge` subclassing openpilot's
own `SimulatorBridge`) feeds a synthetic frame through openpilot's unmodified camerad/CAN/sensor
path; the real `modeld` returns a 33-point planned trajectory in ~5 s. Two provisioning steps make
the prebuilt image boot headless — both baked into `integrations/openpilot/Dockerfile`, with
openpilot itself untouched: (1) write the `build.json` build-metadata file manager needs at
startup (absent in the prebuilt; the commit is the base image tag); (2) run the launch under
`xvfb-run` (already in the image) because manager *preimports every process module* ignoring
`BLOCK`, and importing the raylib UI hangs on GLFW without a display. Run it with
`docker build -t avsec/openpilot-bridge integrations/openpilot && docker run --rm --shm-size=2g
avsec/openpilot-bridge` (the big `--shm-size` is required — VisionIPC uses `/dev/shm`). See
`integrations/openpilot/README.md`.

Either way, run headless like `tools/sim/launch_openpilot.sh`: `SIMULATION=1`, `NOBOARD=1`,
`FINGERPRINT=HONDA_CIVIC_2022`, **blocking** the hardware processes (`camerad,loggerd,encoderd,
micd,...`), then `manager.py`. Blocking `camerad` is exactly the seam we need — the bridge then
feeds frames itself. Keeping the full manager means `calibrationd` supplies the calibration
`modeld` needs (see risk below). This becomes a new Compose service alongside `carla-server` and
the NuRec image. We do **not** need MetaDrive or CARLA installed for frame injection.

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

## Prior art: how others run openpilot in simulation

A survey of existing efforts (Dec 2026) — this validates the bridge-service design and tells us
what to adapt and what to avoid.

**The de-facto standard is openpilot's own `tools/sim` VisionIPC-injection pattern**, which every
effort running the *real* openpilot binaries reuses. The reusable spine is three files in
`openpilot/tools/sim/lib/`:
- `camerad.py` — stands up `VisionIpcServer("camerad")`, RGB→**NV12 (BT.601)**, sends
  `VISION_STREAM_NARROW_ROAD` (+`WIDE_ROAD` with `--dual_camera`) at **1928×1208**, publishes
  `narrow/wideRoadCameraState` with `frameId` + an **identity transform**. Buffers are
  stride/alignment-sensitive (`get_nv12_info`) — get it wrong and modeld reads garbage.
- `simulated_car.py` — impersonates a **Honda Civic 2022**: packs CAN (`WHEEL_SPEEDS`,
  `STEERING_SENSORS`, …) via `opendbc`, publishes `can` + `pandaStates`, and **subscribes to
  `carControl`/`controlsState`** to read steer/accel back. Engagement is faked via cruise buttons.
- `simulated_sensors.py` — IMU (`accelerometer`/`gyroscope`), `gpsLocationExternal`, driver monitoring.

**Upstream dropped CARLA** (PR #30690, 2023‑12‑12; last CARLA bridge in **v0.9.5** / commit
`35c0b199`) and is **MetaDrive-only** now. There is **no maintained third-party openpilot↔CARLA
bridge**. So for CARLA we write a thin CARLA→VisionIPC shim modeled on `camerad.py` — which is
exactly our simulator-agnostic `OpenpilotAVStack` + bridge design. Notably, arXiv **2504.18990**
(openpilot v0.9.7 + MetaDrive closed-loop, 2025) states they chose MetaDrive **because CARLA's
Python env is incompatible with openpilot v0.9.7** — our service boundary (openpilot in its own
container, frames over the wire) sidesteps that conflict entirely.

Representative efforts:

| Effort | Sim / openpilot ver | Integration | Code |
| --- | --- | --- | --- |
| openpilot `tools/sim` (upstream) | MetaDrive / current | the camerad/CAN/sensor injection spine | in-repo (maintained) |
| **DRP** "Dirty Road Patch", USENIX Sec'21 (Sato, …, Chen, UCI) | **LGSVL** / op 0.6.6–0.7.0 | closed-loop ALC attack; BEV↔driver-view patch warp; bicycle motion model | `ASGuard-UCI/DRP-attack` + `ASGuard-UCI/openpilot@lgsvl_bridge` |
| RAP-ALC, NDSS AutoSec'22 (Cao, …, Chen) | CARLA / op 0.8.6 | patch on lead-vehicle rear, EoT to bend predicted path | none |
| LanEvil (2024) | CARLA 0.9.14 / op lane-det | spawn-and-measure lateral deviation | partial |
| **Safety Interventions** arXiv 2504.18990 (2025) | **MetaDrive 0.4.2.3 / op v0.9.7** | real openpilot binaries, closed loop + fault injection + AEB | promised |
| MetAdv (2025) | CARLA 0.9.15 / op + Apollo | three-layer closed loop | none |
| mbalesni/openpilot-pipeline | offline / op 0.8.11 | runs **supercombo** on frames (ONNX→PyTorch); no full binary | repo (stale) |

**Best references to adapt, in order:** (1) upstream `tools/sim/lib/{camerad,simulated_car,
simulated_sensors}.py` — the authoritative injection pattern, our spine; (2) `ASGuard-UCI/DRP-attack`
+ its `lgsvl_bridge` openpilot fork — the only released, security-focused, *closed-loop* openpilot
attack codebase (port the method, not the dead LGSVL/0.6.6 stack); (3) arXiv 2504.18990's
op‑0.9.7 + MetaDrive platform — closest modern maintained-version analog.

**Model note for a future white-box attack:** current openpilot (~0.10+) reportedly **split the
monolithic `supercombo.onnx` into `driving_vision.onnx` + `driving_policy.onnx`** — relevant to a
policy-gradient-style attack (the separable policy is analogous to the Alpamayo white-box target).

**Closed-loop realism caveat (Chen group, repeated across this literature):** low-level PID / GPS /
safety logic can mask a perception-level attack, so open-loop "fool the model" results do **not**
imply a system-level effect — a strong argument for evaluating openpilot inside AVSecTester's
closed loop rather than on single frames.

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

- **A — openpilot image + bridge (done).** `integrations/openpilot/` layers a bridge onto the
  pinned prebuilt and boots `manager.py` headless with `camerad` blocked. Rather than *adapt*
  `tools/sim/lib/...`, the bridge *subclasses* openpilot's `SimulatorBridge` with an `ExternalWorld`
  whose frames/speed are injected, so the camerad/CAN/sensor senders stay openpilot's own code.
  Confirmed: a synthetic frame yields a sane 33-point `modelV2` path in ~5 s (no AVSecTester yet).
  Pinned version decided: `openpilot-prebuilt:90a9ef27…` (Feb‑2026, flat layout, split model).
- **B — `OpenpilotAVStack` + CARLA.** Thin client AVStack returning `Control.trajectory` from the
  model path; configure the CARLA camera to openpilot's reference; one clean closed-loop rollout.
- **C — NuRec.** Supply recorded intrinsics as calibration, resize to a supported warp size; one
  clean rollout.
- **D — comparability.** Confirm the existing metrics read openpilot runs; document any
  trajectory-frame differences vs Alpamayo.
- **Attack surface.** Black-box camera attacks any time. **White-box lane detection is implemented
  end-to-end:** `integrations/openpilot/white_box/` converts the shipped `driving_vision.onnx` to a
  differentiable torch module (onnx2torch) carrying comma's real deployed weights — verified to match
  the real tinygrad model to ~1e-6 — and `white_box/attack/` weaponizes it: a faithful differentiable
  RGB → model-input warp (reproducing modeld's actual input, incl. the `tools/sim` tight-buffer/aligned-read
  shear, to mean ~0.2 of modeld's own `rawPredictions`), a lane-shift objective, PGD, and evaluation on
  the real `modeld` (optimize-on-surrogate / evaluate-on-real). On NuRec scene `023b7fcc` it shifts the
  real model's ego-lane center ~2 m (past the 0.735 m departure threshold) and makes the shifted lane
  confidently detected. Remaining: hold the perturbation across a driven sequence (closed loop) and make
  it physically printable. The literature this mirrors: DRP (Sato et al., USENIX Sec 2021) optimized on
  lane outputs with the same 0.735 m metric but never documented a faithful differentiable openpilot
  model; this does.
