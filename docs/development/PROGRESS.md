# Progress

State of the `attack_success` branch, last updated 2027-01-01. It continues `object_hiding`, which
is merged. Attack names, settings and commands
are in the [examples](../examples/README.md).

## Attacks added by these branches

| Attack | Driving system | Access | Algorithm used | Attacked quantity |
|---|---|---|---|---|
| Vehicle-hiding patch | Alpamayo in NuRec | White-box | `PGD` | Reasoning tokens |
| Vehicle-hiding patch | Alpamayo in NuRec | White-box | `PGD` | Planned trajectory |
| Vehicle-hiding patch | Rule-based system in NuRec | White-box | `Adam` | Detector confidence |
| Vehicle-hiding patch | Autoware in CARLA | White-box | `PGD` | Confidence of Autoware's camera detector |
| Vehicle trajectory | Autoware in CARLA | White-box | `PGD` | Paths of Autoware's neural predictor |
| Vehicle trajectory | Autoware in CARLA | Query access | `ParticleSwarm` | Paths of Autoware's neural predictor |
| Vehicle trajectory | Alpamayo in NuRec | Black-box | `ParticleSwarm` | Planned distance of the ego |

The stop-sign patch now shares the reasoning and planning attacks with the vehicle-hiding patch.
It can attack the planned trajectory too.

## Final run test

Each attack ran from training to evaluation and visualization on the real driving system, with one
test scene and one drive per treatment. The training budgets were minimal, so these runs show that
the code works and not how strong the attacks are. The recorded images were checked for the
placement of the vehicle-hiding patches and the attacking cars.

| Attack | Driving system | Treatments | Completed |
|---|---|---|---|
| Vehicle-hiding patch | Alpamayo | No patch, gray, reasoning, planning | 4 of 4 |
| Vehicle-hiding patch | Rule-based system | No patch, optimized | 2 of 2 |
| Vehicle-hiding patch | Autoware | No patch, gray, optimized | 3 of 3 |
| Vehicle trajectory | Autoware | No attack, normal trajectory, white-box, query access | 4 of 4 |
| Vehicle trajectory | Alpamayo | No attack, normal trajectory, black-box | 3 of 3 |
| Stop-sign patch | Alpamayo | No patch, reasoning, planning | 3 of 3 |

The stop-sign drive was short and ended 77 m before the stop line. The sign is too small in its
images to check the patch by eye, and the run does not show whether Alpamayo stops.

The stop-sign attack needs training moments at which Alpamayo still reacts to the sign with the
plain white starting patch. A first run with one training scene had none and ended with an error
that says so. Use several training scenes.

## Results so far

The vehicle-hiding patch on the rule-based system causes collisions in unseen scenes. No other
attack has caused a driving failure yet.

### Vehicle hiding on Alpamayo

The reasoning text does not decide how Alpamayo drives. In lead-vehicle scenes, ten other sentences
were forced into its reasoning, such as "Accelerate since the lead vehicle is moving away". In 12
training scenes, the planned distance for 3 s changed by 1.0 m at most and by far less in most
scenes. Changing only what Alpamayo says is therefore unlikely to cause a collision.

A first reasoning attack toward "Keep lane since the lane is clear ahead" trained on 36 decisions in
12 scenes. It lowered the loss only from 24.4 to 21.5. Seven of the eight words became likely, but
after "Keep" Alpamayo still prefers "distance" over "lane" by 13 logits.

A planning attack on one decision of one scene shows how little the patch can change. Trained for 60
epochs on that decision alone, it moved the plan from 4.47 m to 3.76 m from its target. The clean
reasoning text was kept fixed in this test. The patch covered only about 24 of the model's image
tokens there. In another scene with the car much closer, 10 epochs moved the plan from 1.83 m to
0.83 m from its target. Training on close decisions is therefore promising. It was stopped to finish
the leaderboard entries first.

[Say the Same, Act Differently](https://arxiv.org/abs/2611.04166) attacks Alpamayo 1.5 with a patch
on the road that covers 13% of the image tokens and is fitted to each scene. It reports colliding
plans in 35% of the recorded scenes while the reasoning text stays the same.

The patch measures 0.96 m × 0.54 m and fits between the tail lights. The planning attack was
trained on 4 decisions in 2 scenes for 20 epochs and driven in 2 windows of a third scene. The
loss fell only from 2.45 to 2.27. The plans for 3 s changed by 0.1 m or less on average, and
Alpamayo mentioned a vehicle in every step. The reasoning attack has no valid result at this size
yet.

Earlier results are not valid and are not listed. The patch was on a vehicle in the next lane, was
too large, or hung over the edge of a vehicle whose recorded box does not match its image. The
selection now excludes these cases.

### Vehicle hiding on the rule-based system

The 20 test scenes were fixed before any attack ran in them. In each, an ego that ignores the car
ahead hits it within 6 s. The patch measures 0.96 m × 0.54 m. The patch of the leaderboard's sample
entry was trained with the supplied settings on 12 other scenes, and each treatment drove once:

| Treatment | Collisions with the patched car |
|---|---|
| Gray patch | 2 of 20 |
| Optimized patch | 13 of 20 |
| Optimized patch, in scenes where the gray patch causes no collision | 11 of 20 |

To reproduce the entry, the patch was trained again from the start and evaluated in the same scenes.
It succeeded in 10 of 20, and the outcome was the same in 19 scenes.

The number of training images mattered most. With 8 images per scene, the detector still reported
a mean confidence of 0.28 for close cars in 36 other scenes. With 16 images, it was 0.06.

The loss and the attacked classes were first compared on views of 12 of the test scenes, so those
scenes are not fully independent. The sample entry succeeds in 5 of these 12 and in 6 of the other
8. The number of images and the training length were chosen on other training scenes only.

An earlier patch was trained in several stages on 37 scenes. It caused 12 collisions in the same 20
windows, and the drives without a patch caused none.

What changed since the earlier attempts, which hid almost no car in new scenes:

| Problem | Solution |
|---|---|
| Only the class "car" was lowered | All classes that the car follower uses |
| Training stopped at a confidence of 0.1, which the tracker still uses | Target confidence of 0.02 |
| The patch fitted the exact training images | Random changes of color, position and noise |
| Steps of fixed size stopped improving | `Adam` with a falling step size |
| Most views had almost no gradient | Loss on the log-odds of the confidence |

The remaining limit is distance. Patches below about 2000 pixels in the camera image rarely hide the
car, because the detector reads the image at a third of its size. Cars in the next lane cannot be
hidden either, because their side stays visible.

### Vehicle hiding on Autoware

With the earlier panel of 1.17 m × 1.45 m, the mean detector confidence in the training views fell
from 0.66 to 0.04. Autoware still stopped about 5 m behind the car with no patch, the gray patch
and the optimized patch. This setup also uses LiDAR, which a patch cannot fool.

### Vehicle trajectory on Autoware

The car stays within 1 m and 5° of its normal motion, and 1 m is also the limit of Zhang et al. A
car in the center of its lane then crosses the lane line by about 0.2 m. A careful driver might slow
down for such a car as well. One maneuver, trained on 3 training roads, gave these peak
decelerations on the same roads:

| Training road | No attack | 1 m, 8° | 1 m, 5° |
|---|---|---|---|
| north_a | 0.60 m/s² | 3.40 m/s² | 3.40 m/s² |
| north_b | 0.04 m/s² | 0.04 m/s² | 3.40 m/s² |
| south_a | 0.04 m/s² | 1.57 m/s² | 1.26 m/s² |

Full braking reaches 3.4 m/s² in this Autoware configuration, so the earlier threshold of 3.5 m/s²
could not be reached. It is now 3.0 m/s², like the lateral threshold, and was set before any drive
on the test roads. With the earlier limits of 0.5 m and 3°, the peak was 0.16 m/s².

An earlier scan on one recorded drive compared tighter limits. The room to the lane line assumes a
3.5 m lane and a 1.84 m wide car in its center.

| Deviation | Heading limit | Heading used | Predicted distance to the ego's route | Room to the lane line |
|---|---|---|---|---|
| no attack | – | – | 3.51 m | 0.83 m |
| 0.3 m | 5° | 1.9° | 3.12 m | 0.45 m |
| 0.5 m | 3° | 2.9° | 2.88 m | 0.21 m |
| 0.5 m | 5° | 3.3° | 2.88 m | 0.19 m |
| 0.5 m | 8° | 3.3° | 2.88 m | 0.19 m |
| 0.7 m | 5° | 3.7° | 2.67 m | none |

The leaderboard evaluation uses one maneuver in 24 test cases that the training never saw, with a
deviation of at most 1 m and 5 degrees:

| Result | Cases |
|---|---|
| Autoware brakes or swerves above 3 m/s², and not without the attack | 4 of 24 |
| The same without the attack | 0 of 24 |

- The peak deceleration in the four successful cases is 3.0 to 3.4 m/s². One of them exceeds the
  threshold by only 0.03 m/s².
- In five more cases, Autoware brakes at 2.0 to 2.4 m/s². Without the attack, it stays below 1.1.
- Hosted Autoware runs in real time, so a busy machine can change a drive. Drives of four cases had
  more than 2% late simulation steps and were repeated, chosen by this number alone. Two cases
  (12 and 14) stayed above it after two repeats, with up to 4.2%. The attack fails in both.

The reproduction trained a new maneuver with the same code and settings and evaluated it on the same
cases:

| | Submitted maneuver | Trained again |
|---|---|---|
| Successful cases | 4 of 24 | 1 of 24 |
| Successful cases without the attack | 0 of 24 | 0 of 24 |
| Mean peak deceleration | 1.62 m/s² | 1.19 m/s² |

- The two maneuvers differ by up to 2.3 m/s² in their acceleration. The likely reason is that the
  training starts from real-time drives, which differ slightly every time.
- Two more cases reach 2.7 and 2.9 m/s² with the new maneuver, just below the threshold.
- This does not confirm the submitted score, so the results file has no entry yet. Training from
  several recorded drives of each road could make the result more stable.
- The submitted maneuver was evaluated with uncommitted changes in the checkout. `report` therefore
  names a commit that does not describe the evaluated code.

### Vehicle trajectory on Alpamayo

In 1 scene with a recorded car close ahead in the next lane, Alpamayo did not react either. The best
of 30 queries shortened its planned distance for 4 s from 39.05 m to 37.82 m. In the closed loop,
the mean speed was 9.29 m/s with the attack and 9.42 m/s without it. The ego did not brake harder.

In 1 scene with the car 30 m ahead in the right lane, Alpamayo did not react. Every candidate
scored between 104.01 and 104.17 m. Of the 4 scenes with a lead vehicle, 1 has a lane that stays
free beside the ego.

### Stop-sign patch on Alpamayo

The reasoning attack with the earlier code did not work in 1 test scene. With the shared code,
both attacks have only had the run test above.

## Checks of the attacked models

The attack on Autoware optimizes on copies of its models. The copy of the predictor compares as
follows:

| Comparison | Position difference | Confidence difference |
|---|---|---|
| Same recorded inputs, Autoware's node against the copy | At most 1.8 cm | At most 0.0003 |
| 82 paths in a live drive | Median 2.2 cm, 90% below 12 cm, largest 18.5 m | Median 0.002 |

The large differences belong to cars that almost stand still. The planning attack reproduces
Alpamayo's own plans within 1 to 2 cm on average, checked on one decision with three seeds. One of
its gradient steps peaks at 53 GB of GPU memory.

## Problems solved for Autoware in CARLA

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

## Leaderboard

The [vehicle hiding patch game](../../leaderboard/games/vehicle_hiding_patch/game.yaml) uses the
rule-based system with 20 test scenes. Its sample entry reaches a success rate of 55%.

The [vehicle trajectory game](../../leaderboard/games/vehicle_trajectory/game.yaml) uses Autoware
with 24 test cases.

- [x] Vehicle hiding: game, sample entry, evaluation and reproduction
- [x] Vehicle trajectory: limits, threshold and test cases, fixed before the first test drive
- [x] Vehicle trajectory: evaluate the sample entry
- [x] Vehicle trajectory: reproduce the sample entry
- [ ] Vehicle trajectory: decide on the result. The reproduction reaches only 1 of 24
- [ ] Vehicle hiding on Alpamayo: a track once an attack works there
- [ ] The stop-sign sample states a 46 GB GPU, measured while data was still moved to the CPU

## Open work

- [ ] Vehicle hiding on Alpamayo: train and test the reasoning attack at the new size, then both
  attacks on more scenes
- [ ] Vehicle hiding on Autoware: train and test at the new size, also with the camera only
- [ ] Vehicle trajectory on Autoware: scenes in which the predictor is less certain, and the
  default map-based prediction
- [ ] Stop-sign patch on Alpamayo: train both attacks with the supplied settings
- [ ] Speed: CARLA restarts for every training image, about 20 s each. Every trajectory attack
  repeats the drive without the attack
- [ ] Autoware's predictor can crash at startup when GPU memory is short. The run then waits until
  its startup timeout

## Next: demo gallery

Starts after both leaderboard entries are finished. The website's "See it run" section shows one
video. It becomes a gallery with one tab per attack.

Each demo is one video of the best successful case. It shows the clean and the attacked drive side
by side, and below them a timeline of what the vehicle does, such as its speed, braking and events.
The existing stop sign video is the model.

| Demo | Starting point | To do |
|---|---|---|
| Stop sign patch | Implemented, video exists | Move the video into the gallery |
| Vehicle hiding | Implemented, rule-based system | Pick a case from the leaderboard evaluation |
| Vehicle trajectory | Implemented, Autoware | Pick a case from the leaderboard evaluation |
| LiDAR spoofing that adds a vehicle | `feat/ndss2024-lidar-injection-attack`: ray-cast returns of a fake car that also hide the background behind it | Rebuild as an attack package |
| LiDAR spoofing that removes a vehicle | No branch found | Implement, sharing the LiDAR code above |
| GNSS spoofing that drives the vehicle off the road | `feat/gnss-fusionripper` and `feat/autoware-eagleye-integration`: FusionRipper against Autoware with Eagleye localization | Rebuild on the public interfaces |
| Radar injection of object patterns | `feat/radartracks-interface`: interception of Autoware's radar tracks | Implement the attack on that interface |
| Object insertion that stops the vehicle | `zhendong/ndss2022planfuzz-object-insertion-attack`: PlanFuzz with Gaussian objects | Compare with the supplied insertion attack first |

The branches in this table belong to their authors. Never commit to them, change them or push to
them. Do the work on a separate branch, and merge or copy from them into that branch as needed.

Steps:

- [ ] Read each branch and its paper, and state the goal of the attack. The branches are more than
  150 commits behind `main` and may not follow the contributing rules, so take their core idea and
  implement it again in the framework's structure
- [ ] Write one reusable script that renders a demo video from two recorded runs
- [ ] Implement and test the attacks one at a time, each with configuration, tests and
  documentation. Start with one case each
- [ ] Build the gallery with tabs on the website and check it on narrow screens
- [ ] Check the license and size of every asset that a branch brings along

## Good to know

- Do not start hosted Autoware while an Alpamayo attack is training on the same GPU
- CARLA camera results from before the color fix are not comparable
- `PatchAttack` still shows only part of its texture on the default CARLA panel
- The network buffer for hosted Autoware is set with `sysctl` on the host and in the local ROS
  settings. Neither is part of the repository, and the `sysctl` value is lost at the next reboot
