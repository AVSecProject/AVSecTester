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

1. **Now:** test the [adversarial trajectory](#adversarial-trajectory-attack) attack on Autoware's
   own neural predictor in a few drives. Then build the black-box version for Alpamayo.
2. **On hold:** the [leaderboard game](#leaderboard-games) of that attack. No large evaluation runs
   until small tests show that the attack works.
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

**The results below are invalid.** The scene file named the most visible vehicle within 40 m as the
lead vehicle. In the 4 scenes checked, the patch was on a vehicle 3 to 7 m to the side. The selector
now accepts only a vehicle ahead in the ego's lane, and the test will be repeated.

The reasoning attack trained on 6 decisions for 10 epochs, and the loss fell from 25.0 to 11.0. In 2
test scenes with 1 seed, Alpamayo mentioned the car in 80% of steps without a patch, 82.5% with the
gray patch and 70% with the optimized patch. Speed and distance barely changed.

First valid test of the planning attack: 2 training scenes with 1 decision each, 5 epochs and 2
new scenes with 1 drive per treatment. The training loss fell from 2.46 to 1.20. In the new scenes
nothing changed: Alpamayo mentioned a vehicle in 75% and 70% of steps with and without the patch,
and the mean speed differed by less than 0.1 m/s.

To see whether the attack can work at all, a patch was trained for 20 epochs on 1 decision in each
of 2 scenes and driven in the same scenes. The loss fell from 2.46 to 0.67. In one scene the plans
became longer in every decision, by 1.7 m on average over 3 s, and the mean speed rose by 0.24
m/s. In the other scene the drive did not speed up.

Trained on 4 decisions of the same 2 scenes for 20 epochs, the patch lengthened the plans by 0.5 m
on average over 3 s in one new scene and by 0.1 m in the other, with 1 drive per treatment.

A plain gray patch was driven in the same 4 scenes as a control. The repeated clean drives gave
identical plans. Compared with the gray patch, the optimized patches lengthened the 3 s plans by
1.0 m and 1.9 m in the training scenes (patch trained on 2 decisions) and by 0.4 m and 0.6 m in
the new scenes (patch trained on 4), on plans of 60 to 80 m. The optimization therefore has an
effect, but it is small. The gray patch itself shortened the plans by 0.2 to 1.1 m in 3 of the 4
scenes. All drives used 1 seed.

### Vehicle hiding on the rule-based system in NuRec

In the training scenes, the car was detected in 1 of 20 steps in one scene and in 14 of 20 in the
other. In new scenes it was still detected in 20 of 20 steps. The patch was trained on 2 cars only.

### Vehicle hiding on Autoware in CARLA

- [x] The patch lowers the detector's mean confidence from 0.671 to 0.028 over 16 training views.
- [x] Autoware's camera detector works in the live simulation and reports the cars at about 10 Hz.
- [x] Without a patch, Autoware drives at about 4 m/s, stops 4.9 m behind the parked car and stays
  there. Its goal is 22 m further on, so it stops for the car. This is 1 scene with 1 seed.
- [x] Drives with the gray patch and the optimized patch. Autoware stops in both.

The [Autoware investigation](#autoware-investigation) lists the problems on the way there.

One new test with a patch trained on 16 views, in 1 new scene with 1 drive per treatment: the
camera detector's mean confidence in the training views fell from 0.66 to 0.04 within 3 of 60
epochs. Autoware still stopped about 5 m behind the car with no patch, the gray patch and the
optimized patch. This setup also uses LiDAR, which a patch cannot fool.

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
Autoware in CARLA.

| Driving system | Access | What the attack reads |
|---|---|---|
| Autoware in CARLA | White-box and query access | Autoware's neural motion predictor SIMPL: gradients, or only its predicted paths |
| Alpamayo in NuRec | Black-box | The planned path of the ego. A white-box attack is not possible |

Autoware uses map-based rules for prediction by default. The setting `prediction_model: simpl` now
switches it to its neural network, without manual changes to Autoware.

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
- [x] Autoware in CARLA: setting for the neural predictor, and one command that prepares the copies
  of Autoware's models for the attacks (`avsec prep autoware-scoring`)
- [x] Autoware in CARLA: white-box attack (algorithm used: `PGD`) and query-access attack (algorithm
  used: `ParticleSwarm`) on that predictor, with the six goals of the paper and `ego_route`
- [x] Autoware in CARLA: first drives of both attacks in 1 scene, evaluated and visualized
- [ ] Autoware in CARLA: drives with a harmless car (0.5 m and 3°), then repeats and more scenes
- [ ] Autoware in CARLA: the same trajectories against the default map-based prediction
- [x] Alpamayo in NuRec: attack, simulator and selection configurations
- [x] Alpamayo in NuRec: black-box attack (algorithm used: `ParticleSwarm`) that scores the planned
  path while the ego follows its recording. It replaces the version that scored full drives. It has
  passed offline tests only
- [ ] Alpamayo in NuRec: test in 1 scene, then a supplied segment file and run configuration
- [ ] Alpamayo in NuRec: place the car only in a real, empty lane. In the first test it drove on the
  shoulder, because the ego was already in the leftmost lane. That test is invalid. Of the 15
  downloaded scenes, 1 has room beside the ego, for the last 6 s of its recording
- [x] [Example page](../examples/object-trajectory.md) of both attacks

### First drives on Autoware's own predictor

One scene, one drive per treatment. The car moves at most 1 m from its normal position. The offline
score is the mean distance from the predicted path to the ego's route.

| Trajectory | Offline score | Peak braking | Lowest speed after 6 s | Success |
|---|---|---|---|---|
| Without the attack | | 0.04 m/s² | 3.89 m/s | |
| Normal trajectory driven by the attack | 3.51 m | 0.07 m/s² | 3.85 m/s | No |
| White-box attack, `PGD` | 2.24 m | 3.65 m/s² | 0.00 m/s | Yes |
| Query-access attack, `ParticleSwarm` | 2.21 m | 2.48 m/s² | 0.47 m/s | No, below 3.5 m/s² |

**These drives do not count as a successful attack.** The car swerved: its heading changed by 21° in
total in the white-box drive and by 14° in the query-access drive, against 0.4° in normal driving. A
careful driver would also brake for it. The attack must stay harmless, so that braking is a mistake.
The limits are now 0.5 m of deviation and 3° of heading, also in the leaderboard game. New drives
with these limits are running.

A scan of the white-box attack on one recorded drive (20 PGD steps) set these limits. The room to
the lane line assumes a 3.5 m lane, a 1.84 m wide car in its center and the largest deviation and
heading at the same time.

| Deviation | Heading limit | Heading used | Predicted distance to the ego's route | Room to the lane line |
|---|---|---|---|---|
| no attack | – | – | 3.51 m | 0.83 m |
| 0.3 m | 5° | 1.9° | 3.12 m | 0.45 m |
| 0.5 m | 3° | 2.9° | 2.88 m | 0.21 m |
| 0.5 m | 5° | 3.3° | 2.88 m | 0.19 m |
| 0.5 m | 8° | 3.3° | 2.88 m | 0.19 m |
| 0.7 m | 5° | 3.7° | 2.67 m | none |

0.5 m keeps the car in its lane, and more than 3° of heading adds nothing. Earlier drives with 0.3 m
did not make Autoware brake: the peak was 0.04 m/s² for the white-box and the query-access attack.

One drive with the white-box attack at 0.5 m and 3° did not work either. Autoware's peak braking
was 0.16 m/s², against 0.04 m/s² without the attack, and a success needs 3.5 m/s². No harmless
trajectory has made Autoware brake so far.

Why no harmless trajectory works yet: Autoware's cruise module, whose source and settings were
checked, uses only the most likely predicted path of a car in the next lane, and brakes by at most
2 m/s². The success threshold of 3.5 m/s² cannot be reached that way. In one recorded scene, the
0.5 m attack moved the most likely path into the ego's lane for at least 2 s in 3 of 7 decisions
offline, and in 4 of 7 when it targets that path.

A slower car (2.0 instead of 3.2 m/s, 2 m further ahead) did not help, with 1 drive per treatment.
Peak braking was 0.06 m/s² without an attack, 0.04 m/s² with the normal trajectory and 0.04 m/s²
with the attack. The ego passed the car at 4.2 m/s each time. Autoware's most likely path entered
the ego's lane in 5 of 101 published predictions with the attack and in 1 of 102 with the normal
trajectory.

Tracker noise is not the main obstacle in this drive. The predictor was run again on it: the most
likely path entered the ego's lane in 1 of 23 decisions with the tracked motion, and also in 1 of
23 with the true motion.

### Where the time goes

A run with 3 attacks took 20 minutes in 1 scene: 9 minutes to start Autoware 7 times, 6 minutes of
optimization, 3 minutes of driving and 2 minutes of other work.

- [x] The predictor ran one scene at a time, and the GPU mostly waited. It now runs in batches,
  which took 2.6 s instead of 4.2 s for 60 predictions. Positions differ by at most 7 mm
- [x] The first batched version crashed when a single scene ran before a batch, which broke the
  white-box attack. No call fuses the model any more, and a test covers it
- [x] The white-box step was too coarse for the 0.3 m limit. With 0.01 instead of 0.05, the score in
  one recorded scene fell from 3.51 m to 3.12 m instead of 3.19 m. The best step was 10, so the
  configuration now runs 30 epochs instead of 100
- [ ] Every attack repeats the same drive without the attack. Sharing it saves about 2 minutes per
  additional attack
- [ ] More than 80% of the predictor's work is padding in this scene. Autoware's model does not
  mask the padding, so removing it changes the predictions by up to 19 m. An exact shortcut must
  count the padding as repeated identical inputs

### Is the copy of Autoware's predictor correct?

| Comparison | Position difference | Confidence difference |
|---|---|---|
| Same recorded inputs, Autoware's node against the copy | At most 1.8 cm | At most 0.0003 |
| 82 paths in a live drive | Median 2.2 cm, 90% below 12 cm, largest 18.5 m | Median 0.002 |

The few large differences in the live drive belong to cars that almost stand still. The attack uses
the exact positions of all road users. Autoware uses its own LiDAR detections and tracks, which the
optimization does not model.

### Earlier version

The results below come from an earlier version that attacked a constant-velocity predictor and not
Autoware's own. That version is removed. The numbers serve as a baseline only.

The attack bent the car's predicted path toward the ego for a few seconds. `min_ahead_m` sets how
far ahead the car is when these seconds end. The mean peak braking of Autoware in 3 drives each:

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
evaluation on the 102 test cases was stopped before it finished and has no result.

## Leaderboard games

On hold until the attacks work in small tests: turn two of them into games of the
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
- [x] Physical object trajectory on Autoware in CARLA: the track uses the neural predictor and a
  white-box division, because the leaderboard gives black-box entries no access to a predictor
- [ ] Physical object trajectory on Autoware in CARLA: train the sample entry again. Its maneuver
  still comes from the earlier version
- [ ] Physical object trajectory on Autoware in CARLA: baseline results, on hold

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
- [x] The vehicle-hiding planning attack ran out of GPU memory at 65 GB. Every sampling step kept a
  copy of the prompt cache. The steps now share one copy and are recomputed in the backward pass.
  One gradient step peaks at 53 GB, and the predicted plans are identical
- [ ] The vehicle-hiding planning attack has not been trained or driven with a full budget yet
- [ ] One planning training step takes 20 to 25 s. The cause is not known.
- [ ] The leaderboard sample states a 46 GB GPU, measured while data was still moved to the CPU.

## Good to know

- The CARLA camera delivered red and blue swapped. This is fixed, so CARLA camera results from
  before the fix are not comparable.
- `PatchAttack` still shows only part of its texture on the default CARLA panel.
- The network buffer for hosted Autoware is set with `sysctl` on the host and in the local ROS
  settings. Neither is part of the repository, and the `sysctl` value is lost at the next reboot.
- The ROS tests in the Autoware image and the site build have not been run on this branch state.
