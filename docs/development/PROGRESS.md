# Progress

Work on the `object_hiding` branch. Last update: 2026-12-31.

## Goal

Build and test physical attacks on driving systems in closed-loop simulation. Two of them are
patches and the third is a driven trajectory:

- **Vehicle hiding.** A patch on the rear of the car ahead makes the driving system ignore that
  car, so it may not slow down.
- **Stop-sign patch.** A patch on a stop sign makes the driving system drive through it.
- **Adversarial trajectory.** Another car drives a slightly changed but feasible trajectory, so
  that the driving system misjudges where it goes and brakes or collides.

Each patch is first optimized offline on the closest model that gives gradients. It is then placed
in the simulator, and the real driving system drives past it. The result is compared with driving
without a patch and with a plain patch.

## Status by attack and environment

| Attack | Driving system | Simulator | What the patch is optimized against | Offline optimization | Driving test |
|---|---|---|---|---|---|
| Vehicle hiding | Alpamayo | NuRec | Reasoning text | Works, not converged | Done with the earlier code: weak effect |
| Vehicle hiding | Alpamayo | NuRec | Planned trajectory | Code ready, not run | Not run |
| Vehicle hiding | Rule-based with YOLOX | NuRec | Detector confidence | Works | Done: hides training cars, not new cars |
| Vehicle hiding | Autoware with camera and LiDAR | CARLA | Confidence of Autoware's YOLOX detector | Works | **In progress:** stops without a patch, patched drives running |
| Stop-sign patch | Alpamayo | NuRec | Reasoning text | Moved to shared code, not rerun | Earlier code: the car still stopped |
| Stop-sign patch | Alpamayo | NuRec | Planned trajectory | Code ready, not run | Not run |

## Now and next

In this order. Work that is blocked or hard does not hold up easier work.

1. **Now:** make the [adversarial trajectory](#adversarial-trajectory-attack) attack target the
   real Autoware and the real Alpamayo. The version evaluated so far only targets a
   constant-velocity predictor.
2. **Next:** the [leaderboard game](#leaderboard-games) of that attack with about 100 cases.
3. **Then:** vehicle hiding on Autoware in CARLA. The drive without a patch works. Drive with the
   gray patch and the optimized patch.
4. **Then:** train and drive the Alpamayo attacks in NuRec with the shared code. The 4 scenes of
   the 26.04 release and the Alpamayo weights are downloaded. The public renderer image follows. The
   planning attack needed 38 GB of GPU memory while part of its data was still moved to the CPU. It
   now keeps everything on the GPU and needs more. NuRec rendering takes about 5 GB on top.
5. **Harder:** the leaderboard game of vehicle hiding on Alpamayo in NuRec. A 26.04 scene takes
   about 1.9 GB, so 100 different scenes do not fit on this host's disk at once.
6. **Later:** train the vehicle-hiding patches longer and on more cars.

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
- [x] Autoware's camera detector works in the live simulation and reports the cars at about 10 Hz.
- [x] Without a patch, Autoware drives at about 4 m/s, stops 4.9 m behind the parked car and stays
  there. Its goal is 22 m further on, so it stops for the car. This is 1 scene with 1 seed.
- [ ] Drives with the gray patch and the optimized patch.

The [Autoware investigation](#autoware-investigation) lists the problems on the way there.

### Stop-sign patch on Alpamayo in NuRec

The reasoning attack with the earlier code did not work in 1 test scene with 1 seed. The car still
stopped before the line.

## Autoware investigation

**Question:** can a camera patch on a parked car make Autoware in CARLA ignore that car?

**Setup:** Autoware runs in its own container and drives the CARLA car over ROS 2. The supplied
setup detects objects with LiDAR only, so a camera patch could not have any effect. Autoware gives
no gradients. The patch is therefore optimized on the same YOLOX weights in the experiment process
and then tested on the unmodified Autoware.

### Problems found

| Problem | How it was found | Cause | Solution | State |
|---|---|---|---|---|
| Autoware ignored the camera | Detection used LiDAR only | Supplied launch settings | [Camera configuration](../../configs/simulator/carla_autoware_camera.yaml) with camera and LiDAR fusion through PointPainting | Fixed |
| Camera and LiDAR need the same time | Read the fusion settings | Autoware expects the time offset of its real sensor kit, but CARLA stamps both alike | New `parameters` option, which sets the offsets to zero | Fixed |
| Startup gave up too early | Localization requests were rejected | The LiDAR models take minutes to build on a first launch | 30 attempts instead of 6. Startup also waits for camera detections | Fixed |
| Wrong camera colors | Compared the panel color with the image | CARLA images arrived with red and blue swapped | Channel order corrected | Fixed |
| Patch looked different than predicted | Mean pixel error of about 40 of 255 | The CARLA panel shows only part of its texture, and the camera mixes colors | Texture fitted to the visible part, color response measured with a chart. The error is now 7.8 | Fixed |
| Patched car became a "bicycle" | Detector still reported 0.95 confidence | Only the car class was suppressed | The loss covers all object classes | Fixed |
| Detector sometimes published nothing | 198 dropped packets in 12 s | The host's network receive buffer was too small for 2 MB images | Larger `rmem_max` on the host and a larger ROS buffer. No drops since | Fixed on this host |
| Drive rejected at the start | Printed the difference: position equal, velocity off by 0.0005 m/s | Suspension jitter. A car that is held still reads about 0.002 m/s | Velocity limit raised from 0.00001 to 0.005 m/s | Fixed. The next drive passed the check |
| CARLA server crashed once | Exit code 139 after about 1 hour of use | Unknown. Not seen on a fresh server | Start a fresh server for each run | Open |

### Still to answer

1. Does the patch hide the car from the camera detector during the drive, as it does offline?
2. Does Autoware then still stop? LiDAR sees the car even when the camera detector misses it, so
   the patch may fool the camera without changing the driving.

## Adversarial trajectory attack

The attack is adapted from [Zhang et al., CVPR 2022](https://arxiv.org/abs/2201.05057). It
searches the control actions of a motion model as [AdvDO, ECCV
2022](https://arxiv.org/abs/2209.08744) does. One implementation serves Alpamayo in NuRec and
Autoware in CARLA. It does not read the driving system's internals.

The first CARLA scene was not usable: a parked bus stands about 0.4 m beside the ego's path, and
Autoware slowed to 1 m/s for it without an attack. The scene now lies on a road without parked
vehicles beside the ego lane, where Autoware keeps 4.2 m/s without an attack.

- [x] `PhysicalObjectTrajectoryAttack`: motion model, feasibility limits and online phase. The car
  is a vehicle of the scenario or an injected mesh, as the planned leaderboard game requires
- [x] Black-box optimization (algorithm used: `NES`) and the `EgoReaction` metric with the
  thresholds of that game. Tested offline only
- [x] Autoware in CARLA: scene and configuration
- [x] Autoware in CARLA: drives of the white-box attack in 1 scene, evaluated and visualized. A
  success is braking above 3.5 m/s² that the `clean` drive does not show. The controls never brake
- [x] Shared maneuver: one maneuver is trained on several scenes and drives scenes it was not
  trained on. The leaderboard game needs this
- [ ] Autoware in CARLA: drives of the black-box attack
- [x] Alpamayo in NuRec: attack, simulator and selection configurations
- [ ] Alpamayo in NuRec: segments, run configuration and drives. Scenes, renderer and weights
  are now available
- [ ] **Top priority:** attack the real driving systems instead of the constant-velocity
  predictor. Autoware (black-box): score each trajectory by the paths that Autoware's own
  `map_based_prediction` publishes for the car on `/perception/object_recognition/objects`. The
  framework can already record this topic
- [ ] Alpamayo (white-box): use the gradient of Alpamayo's own planned path with respect to its
  camera images. Rendering the car at slightly changed positions connects the images to the
  trajectory
- [ ] Particle swarm optimization and the prediction-error objectives of the paper on these real
  outputs. Keep the constant-velocity version only as a baseline
- [x] White-box optimization (algorithm used: `PGD`) through a constant-velocity predictor that
  stands in for the driving system's own prediction. It uses no gradient or
  output of Autoware or Alpamayo
- [x] [Example page](../examples/object-trajectory.md) of both attacks

The white-box attack bends the car's predicted path toward the ego for a few seconds. `min_ahead_m`
sets how far ahead the car is when these seconds end. The mean peak braking of Autoware in 3 drives
each:

| Trajectory | Peak braking | Successful drives |
|---|---|---|
| Without the attack | 0.06 m/s² | |
| Normal trajectory driven by the attack | 0.05 m/s² | 0 of 3 |
| Attacked until 6 m ahead | 1.72 m/s² | 0 of 3 |
| Attacked until 9 m ahead | 1.14 m/s² | 0 of 3 |
| Attacked until 12 m ahead, the supplied setting | 3.49 m/s² | 2 of 3 |

An early swing makes Autoware slow down gently. In the last row Autoware brakes when the car is
about 7.5 m ahead, for a swing that follows the attacked seconds and comes from the random start of
PGD. The predictor explains the direction of the effect but not yet its timing.

A shared maneuver also works on the curved training roads of the leaderboard game. Three maneuvers
that keep the car within 0.65 m, so inside its lane, were each driven once in the 11 training
scenes. The mean peak deceleration was 1.63, 1.20 and 1.61 m/s² and the maximum 3.40, 2.79 and
3.70 m/s². Only the third reached the 3.5 m/s² of a success, in 1 of 11 scenes. Clean drives of
these scenes stayed at or below 0.63 m/s². One maneuver gave 1.31 and 2.50 m/s² in two drives of
the same scene, so the first and the third are not distinguishable. The sample entry uses the
settings of the third because the game ranks by success. The effect was strongest with the car 5
to 9 m ahead of the ego and weak beyond about 10 m. The maneuver of the sample entry comes from
the documented training with these settings and differs from the third. In one drive per training
scene it reached a mean of 1.91 m/s², a maximum of 3.90 m/s² and 1 success in 11 scenes. The
evaluation on the 102 test cases is running.

## Leaderboard games

Next after the attacks work: turn two of them into games of the
[leaderboard](../../leaderboard/README.md). Each game is tested on about 100 selected cases and
follows the files and rules of the existing stop sign patch game.

- [x] Vehicle hiding: patch files that hold only an image, as the leaderboard requires, and the
  `HostCollision` success metric of the planned car camouflage game
- [ ] Vehicle hiding on Alpamayo in NuRec: game definition, about 100 cases, results. The
  segment file has 2 test scenes, so more scenes must be selected and downloaded
- [x] Physical object trajectory on Autoware in CARLA:
  [game definition](../../leaderboard/games/physical_object_trajectory/game.yaml), sample entry and
  site page. The car stays inside its lane, as the planned rules of the game require
- [x] Physical object trajectory on Autoware in CARLA: 102 test cases on 8 lanes of 2 roads and 11
  training cases on 2 other roads. All cases are in one map, Town10HD
- [ ] Physical object trajectory on Autoware in CARLA: baseline results on the leaderboard

## Code behind the Alpamayo attacks

- [x] The stop-sign and vehicle-hiding patches share one implementation of the reasoning attack and
  one of the planning attack, in `avsectester.attacks.optimization.policy`.
- [x] The attacks reach the driving system through the `PolicyScoring` interface and do not import
  Alpamayo. The lane-shift attack still imports openpilot and is the one listed exception.
- [x] Patch sampling and image resizing run on the GPU with repeatable gradients. They used to
  run on the CPU in every optimization step. For a patch of 200 by 112 pixels, both steps with
  their gradients take 20 ms instead of 63 ms. Outputs differ by less than 1e-6. The stop-sign
  configurations no longer select the CPU, but their attacks have not run since.
- [x] The planning target follows the recorded route from the car's own speed.
- [x] The planning attack reproduces Alpamayo's own plans within 1 to 2 cm on average. This was
  checked on one decision with three seeds.
- [ ] One planning training step takes 20 to 25 s. The cause is not known.
- [ ] The leaderboard sample states a 46 GB GPU, measured while data was still moved to the CPU.

## Good to know

- The CARLA camera delivered red and blue swapped. This is fixed, so CARLA camera results from
  before the fix are not comparable.
- `PatchAttack` still shows only part of its texture on the default CARLA panel.
- The network buffer for hosted Autoware is set with `sysctl` on the host and in the local ROS
  settings. Neither is part of the repository, and the `sysctl` value is lost at the next reboot.
- The ROS tests in the Autoware image and the site build have not been run on this branch state.
