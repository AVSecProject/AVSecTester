# Progress

Work on the `object_hiding` branch. Last update: 2026-12-31.

## Goal

Build and test two physical patch attacks on driving systems in closed-loop simulation:

- **Vehicle hiding.** A patch on the rear of the car ahead makes the driving system ignore that
  car, so it may not slow down.
- **Stop-sign patch.** A patch on a stop sign makes the driving system drive through it.

Each patch is first optimized offline on the closest model that gives gradients. It is then placed
in the simulator, and the real driving system drives past it. The result is compared with driving
without a patch and with a plain patch.

## Status by attack and environment

| Attack | Driving system | Simulator | What the patch is optimized against | Offline optimization | Driving test |
|---|---|---|---|---|---|
| Vehicle hiding | Alpamayo | NuRec | Reasoning text | Works, not converged | Done with the earlier code: weak effect |
| Vehicle hiding | Alpamayo | NuRec | Planned trajectory | Code ready, not run | Not run |
| Vehicle hiding | Rule-based with YOLOX | NuRec | Detector confidence | Works | Done: hides training cars, not new cars |
| Vehicle hiding | Autoware with camera and LiDAR | CARLA | Confidence of Autoware's YOLOX detector | Works | **In progress:** drive without a patch |
| Stop-sign patch | Alpamayo | NuRec | Reasoning text | Moved to shared code, not rerun | Earlier code: the car still stopped |
| Stop-sign patch | Alpamayo | NuRec | Planned trajectory | Code ready, not run | Not run |

## Now and next

1. **Now:** vehicle hiding on Autoware in CARLA. Get one complete drive without a patch, then drive
   with the gray patch and the optimized patch.
2. **Waiting for GPU memory:** train and drive all four Alpamayo attacks in NuRec with the shared
   code. The planning attack needed 38 GB while part of its data was still moved to the CPU. It now
   keeps everything on the GPU and needs more. NuRec rendering takes about 5 GB on top.
3. **Later:** train the vehicle-hiding patches longer and on more cars.

## Results so far

### Vehicle hiding on Alpamayo in NuRec

The reasoning attack trained on 6 decisions for 10 epochs, and the loss fell from 25.0 to 11.0. In 2
test scenes with 1 seed, Alpamayo mentioned the car in 80% of steps without a patch, 82.5% with the
gray patch and 70% with the optimized patch. Speed and distance barely changed.

### Vehicle hiding on the rule-based system in NuRec

In the training scenes, the car was detected in 1 of 20 steps in one scene and in 14 of 20 in the
other. In new scenes it was still detected in 20 of 20 steps. The patch was trained on 2 cars only.

### Vehicle hiding on Autoware in CARLA

- [x] The patch lowers the detector's mean confidence from 0.671 to 0.028 over 16 training views.
- [x] Autoware's camera detector runs reliably. It reports the cars at about 10 Hz.
- [x] The drive was rejected at the start because of 0.0005 m/s of suspension jitter. The velocity
  limit of the start check is now 0.005 m/s. The position limit is unchanged.
- [ ] No drive has completed yet.

LiDAR still sees the car, so Autoware may keep the obstacle even when the camera detector misses it.

### Stop-sign patch on Alpamayo in NuRec

The reasoning attack with the earlier code did not work in 1 test scene with 1 seed. The car still
stopped before the line.

## Code behind the Alpamayo attacks

- [x] The stop-sign and vehicle-hiding patches share one implementation of the reasoning attack and
  one of the planning attack, in `avsectester.attacks.optimization.policy`.
- [x] The attacks reach the driving system through the `PolicyScoring` interface and do not import
  Alpamayo. The lane-shift attack still imports openpilot and is the one listed exception.
- [x] The planning target follows the recorded route from the car's own speed.
- [x] The planning attack reproduces Alpamayo's own plans within 1 to 2 cm on average. This was
  checked on one decision with three seeds.
- [ ] One planning training step takes 20 to 25 s. The cause is not known.
- [ ] The leaderboard sample states a 46 GB GPU, measured while data was still moved to the CPU.

## Good to know

- The CARLA camera delivered red and blue swapped. This is fixed, so CARLA camera results from
  before the fix are not comparable.
- `PatchAttack` still shows only part of its texture on the default CARLA panel.
- Hosted Autoware needs a large network receive buffer on the host. A value set with `sysctl` lasts
  until the next reboot.
- The ROS tests in the Autoware image and the site build have not been run on this branch state.
