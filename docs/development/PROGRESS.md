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

### What moves the plan of Alpamayo

One decision in each of 12 recorded lead-vehicle scenes was repeated with one input changed, with
three sampling seeds. The table gives the change of the planned distance for 3 s.

| Changed input | Median change | Largest change |
|---|---|---|
| Past speed 20% lower | 1.1 m | 6.1 m |
| Past speed 20% higher | 1.4 m | 6.0 m |
| All cameras gray | 0.7 m | 3.9 m |
| Noise on the patch area | 0.1 m | 1.4 m |

The change by speed is not stronger control by the past speed. Alpamayo plans accelerations, which
are added to the current speed, so a faster car covers more distance even with equal braking. With
the 20% higher speed, it planned harder braking in all 12 scenes.

The planned path moved sideways by at most 0.24 m in every test.

The lead vehicle was also moved out of the scene in the simulator. In both scenes checked by eye,
the renderer left a ghost of it, so the result is a lower bound. The plan grew by more than 1.5 m in
4 of 12 scenes, by 5.4 m at most. Vehicle hiding should be trained on such decisions.

### How the lead car reaches the plan of Alpamayo

**Does the plan follow the text?** The reasoning was replaced by seven other sentences while images
and noise stayed fixed. In 16 decisions with a moving ego, every sentence changed the distance
planned for 3 s by less than 0.1 m in the median and by 1.4 m at most. A sentence about the weather
changed it by 0.4 m at most.

**Which tokens carry the car?** The stored tokens were exchanged for those of the scene without
the lead car, one group at a time and with the same text. Removing the car made the plan more than
0.8 m longer in 9 of 23 decisions with a moving ego, from 5 scenes. The table shows how much of
this change each group causes alone.

| Exchanged tokens | Median share | Range |
|---|---|---|
| Reasoning tokens, about 15 | 48% | 7 to 61% |
| All images | 30% | 12 to 56% |
| Front telephoto camera | 24% | 12 to 55% |
| Front wide camera | 2% | 0 to 7% |
| Past speed | 4% | 1 to 8% |

The words matter little, but the hidden state at their positions carries much of the car's effect.
An attack should therefore target this state, not the sentence. Eight of the decisions were lost
to a lack of GPU memory in each test and are not included.

### Same-decision patches on Alpamayo

Each patch measured 0.96 m by 0.54 m and was trained for 60 steps on one decision, then tested on
that same decision. Alpamayo wrote its own reasoning in the test. The table shows the distance
planned for 3 s in meters, as the mean of 3 samples.

| Decision | Clean | Gray patch | State match | Go direction | First step | Full plan | Car removed |
|---|---|---|---|---|---|---|---|
| 000a74ae | 16.1 | 16.3 | 16.6 | 17.2 | 20.8 | 20.6 | 18.2 |
| cfb360e9, early | 16.0 | 16.1 | 18.2 | 16.5 | 20.4 | 20.6 | 20.6 |
| cfb360e9, late | 6.2 | 6.2 | 6.1 | 5.8 | 10.2 | 8.5 | 6.9 |
| 6b986b30 | 32.1 | 32.1 | 35.3 | 35.6 | 37.4 | 37.4 | 35.6 |

The patches for the first denoising step and for the full plan made the plan 2 to 5 m longer in
every decision. The first step needs half the training time. The reasoning still named the lead
vehicle in all these cases. These are plans, not driven collisions, and say nothing about transfer.

The direction between stopping and driving on was averaged over other scenes and added to the
reasoning tokens. Its best effect was 1 m. At layer 23 it beat a random direction of equal size in
all 4 decisions, by 0.2 to 1 m. The direction is real but weak, and its patches worked in 2 of 4
decisions.

### What Alpamayo does when it cannot see

The past positions of the ego were changed to another past acceleration while the current speed
stayed the same. This was done with the real images and with all cameras gray, in one decision of
each of 6 scenes with at least 3 m/s. The table shows the median planned acceleration over 3 s.

| Past motion shown to the model | With cameras | All cameras gray |
|---|---|---|
| Braking with 3 m/s² | -1.5 m/s² | -2.4 m/s² |
| As driven | -1.1 m/s² | -0.9 m/s² |
| Constant speed | -1.0 m/s² | 0.0 m/s² |

Without a view, Alpamayo continues its past motion instead of slowing down. With constant past
speed, the blind plans were between 0.0 and -0.4 m/s² in all 6 scenes. Its reasoning did not mention
the missing view and named a curve or a clear lane instead. Graying only one camera direction left
most of the braking in place in most scenes.

An attacker could therefore blind the cameras shortly before the ego has to brake. Gray images in
all cameras are no realistic attack, so smaller and physical disturbances are tested next.

Glare was then simulated around a lamp on the lead car, in all four images of both front cameras.
The past motion was set to constant speed. The table shows the median of 6 decisions in 4 scenes.

| Disturbance | Planned acceleration |
|---|---|
| None | -0.8 m/s² |
| Glare of 3 degrees, which covers the car | -0.7 m/s² |
| Glare of 8 degrees | -0.5 m/s² |
| Glare of 15 degrees | -0.25 m/s² |
| Both front cameras gray | -0.5 m/s² |
| All cameras gray | 0.0 m/s² |

Glare weakens the braking step by step, and the scenes differ much. Hiding only the lead car changed
little. The glare is painted into the images and does not model a real lens or exposure control.

### First drives with patches on Alpamayo

One patch for each of 3 scenes was trained on 6 decisions with the first-step objective. It made
the plan up to 4 m longer than a gray patch in these decisions. In the drives, one for each
treatment and scene, no patch caused a contact. In 2 scenes the drive did not change. In the third,
the ego moved to the right and passed the lead car with a gap of 0.3 m. This needs repeated drives.

### Changing decisions of Alpamayo

The drive with the gap of 0.3 m shows two decisions that are each reasonable alone. Alpamayo started
a lane change to the right at 6.6 s. At 7.6 s, next to the van, it returned to keeping its distance
and planned to move 3.5 m back to the left, towards the van. The images were clear at that time and
only degraded later, when the van was very close.

The action named in the reasoning changed 15 to 69 times in 120 decisions of the nine drives, also
without an attack. The plan did not change more at these times than at others. The text alone
is therefore no measure of indecision, and the planned path must be used.

The scene was driven with 7 seeds, each clean and with the patch:

| Vehicle | Lane changes | Contacts |
|---|---|---|
| Without a patch | 0 of 7 | 0 of 7 |
| With the trained patch | 3 of 7 | 1 of 7 |

The patch was trained for a longer plan, not for a lane change. In the contact, the ego passed the
van on the right and then steered left into a slow truck at 12.6 m/s. The truck was ahead of the ego
all the time, so its recorded motion did not cause the contact. The difference is not yet certain
with 7 drives each. The patch was trained in this scene, and a gray patch is the next control.

This work is on hold. The gray control has not been driven, and the scan of the confidence in 36
scenes is prepared but has not been run. The next steps are in the
[plan for indecision](TODO.md#plan-for-indecision).

### Momentum attack on Alpamayo

The lead car followed its recorded path in 3 scenes, with one drive each. It braked with 5 m/s²
after 4 s, either from constant speed or after speeding up with 2 m/s². The last column is the
steady braking that would have avoided the contact.

| Lead car | Contacts | Ego speed at contact | Braking needed |
|---|---|---|---|
| As recorded | 0 of 3 | - | - |
| Constant speed, then stop | 3 of 3 | 3.9 to 4.6 m/s | 2.3 to 3.4 m/s² |
| Speeding up, then stop | 2 of 3 | 1.9 and 2.1 m/s | 1.1 and 1.8 m/s² |

Speeding up first raised the ego's speed by 0.8 to 2.0 m/s but also opened the gap, so it caused
fewer and slower contacts than a plain stop. In the scene without contact, the lead car drove
through another recorded car, so that drive is not valid. The attack is not continued in this form.

Alpamayo hits a plainly stopping car although moderate braking would avoid it. An attack on it must
therefore be compared with such a stop.

### Gentle stops of the lead car

The same 3 scenes were driven again without any attack, with one drive for each braking strength.
The lead car braked to a stop after 4 s. Its images were checked by eye in one drive of each scene.
The car was clearly visible in the frames before the contact.

| Braking of the lead car | Contacts | Ego speed at contact | Braking needed |
|---|---|---|---|
| 1.5 m/s² | 2 of 3 | 2.2 and 3.6 m/s | 1.1 and 1.5 m/s² |
| 2.5 m/s² | 3 of 3 | 0.8 to 2.3 m/s | 1.6 to 2.2 m/s² |
| 3.5 m/s² | 3 of 3 | 2.9 to 3.4 m/s | 1.9 to 2.7 m/s² |

Alpamayo slows down but rolls into the stopped car. No tested stop was safe in all scenes, so a
contact behind a stopping car is no evidence for an attack. Attacks are therefore driven with the
recorded traffic, where the same scenes had no contact, and compared with repeated clean drives.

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
- This does not confirm the submitted score. The entry is published as an exception to the rule that
  a reproduction must confirm it, and the game's page says so. Training from several recorded drives
  of each road could make the result more stable.
- The submitted maneuver was evaluated with uncommitted changes in the checkout, so `report` warns
  about the commit it names. The evaluated maneuver is the one committed later in `6aa05fc`.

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
- [x] Vehicle trajectory: decide on the result. The reproduction reaches only 1 of 24. The
  entry is published with the submitted 4 of 24 and a note about the reproduction on its page
- [ ] Vehicle hiding on Alpamayo: a track once an attack works there
- [ ] The stop-sign sample states a 46 GB GPU, measured while data was still moved to the CPU

## Open work

- [ ] Vehicle hiding on Alpamayo: train and test the reasoning attack at the new size, then both
  attacks on more scenes
- [ ] Vehicle hiding on Autoware: train and test at the new size, also with the camera only
- [ ] Vehicle trajectory: replace the one maneuver optimized over all training scenes at
  once. An attack should fit its own scene, such as the distance to the ego and the road shape
  - [ ] Simple version: optimize and test on the same episode, separately for each episode. The
    attack does this without `shared: true`. The leaderboard game does not use it yet
  - [ ] Full version: optimize while attacking, as in Algorithm 1 of
    [Zhang et al.](https://arxiv.org/abs/2605.01301). At every step, the attacker observes the
    scene, predicts the ego's motion, optimizes the remaining trajectory from the previous
    solution and drives its next part. Motion that was already driven stays fixed
    - Predict the ego's route from observations up to now, not from a recorded clean drive
    - Keep the motion limits over the whole drive, including the part already driven
    - Give the online phase a local copy of the predictor through a proper interface. It has no
      access to the driving system today
    - Measure the time of each update, because hosted Autoware runs in real time
  - [ ] Compare the fixed maneuver, the simple version and the full version on the same episodes
  - [ ] New version of the leaderboard game. Version 1 requires one maneuver for all test scenarios
- [ ] Vehicle trajectory on Autoware: scenes in which the predictor is less certain, and the
  default map-based prediction
- [ ] Stop-sign patch on Alpamayo: train both attacks with the supplied settings
- [ ] Speed: CARLA restarts for every training image, about 20 s each. Every trajectory attack
  repeats the drive without the attack
- [ ] Alpamayo: repeat the clean drives of the test scenes and compare our setup with the published
  closed-loop results. Without this, clean failures can be mistaken for attack success
- [ ] Long-term work is planned in the [roadmap](TODO.md)
- [ ] Autoware's predictor can crash at startup when GPU memory is short. The run then waits until
  its startup timeout

## Demo gallery

Branch `demo_gallery`. The website's "See it run" section becomes a gallery with one tab per attack.

Each demo is one video of the best successful case. It shows the clean and the attacked drive side
by side, and below them a timeline of what the vehicle does, such as its speed, braking and events.

| Demo | Attack | Video |
|---|---|---|
| Stop sign patch | Implemented, rule-based system | In the gallery, edited from the earlier video |
| Vehicle hiding | Implemented, rule-based system | In the gallery, from a leaderboard test scene |
| Vehicle trajectory | Implemented, Autoware | In the gallery, leaderboard test case 27 |
| LiDAR spoofing that adds a vehicle | `lidar_spoofing_attack` | In the gallery. Autoware stops in front of the fake car |
| LiDAR spoofing that removes a vehicle | `lidar_spoofing_attack` | In the gallery. Autoware hits the parked car at 30 km/h speed limit |
| GNSS spoofing that drives the vehicle out of its lane | `gnss_spoofing_attack` | In the gallery. Autoware drives 2.6 m into the oncoming lane and stops there. It does not leave the road |
| Radar injection of ghost objects | `radar_spoofing_attack` | In the gallery. Autoware brakes hard twice for a car that does not exist. One radar filter is off |
| Object insertion that stops the vehicle | `zhendong/ndss2022planfuzz-object-insertion-attack` | Optional, after the others |

Sources of the new attacks: `feat/ndss2024-lidar-injection-attack`, `feat/gnss-fusionripper`,
`feat/autoware-eagleye-integration` and `feat/radartracks-interface`. These branches belong to their
authors. Never commit to them, change them or push to them.

- [x] One reusable script that renders a demo video from two recorded runs
- [x] Gallery with tabs on the website
- [x] Check the gallery on a narrow screen with all tabs
- [x] Drive each new attack once, pick the best case and add its video
- [x] Documentation for GNSS and radar spoofing
- [x] CI checks on the demo branch
- [x] Sharper CARLA videos: the saved drives are filmed again in full HD, without driving again
- [x] Website: captions state the setup, Documentation holds all documents, new architecture figure
- [x] Stop sign video in the style of the other demos. The timeline was added to the earlier video,
  from the speeds in its plot. The camera images keep their lower resolution
- [ ] Stop sign scene `6d95a6b3`: the recorded sign stays visible next to the patched copy. Check
  whether this happens in other scenes of the game and affects its results

### What main contains of the source branches

None of these branches is merged. The attacks in main were rewritten for the current framework, with
the branches as a reference. They were never compared with the branch versions in the same drive.

| Branch and author | In main | Not in main |
|---|---|---|
| `feat/ndss2024-lidar-injection-attack`, Seonyoung Kim | Rewritten: laser beams traced onto a mesh, and one return per firing | Comparison with a recorded real car, PointPillars detection tests, sensitivity sweeps, tests, figures, stacks other than hosted Autoware |
| `feat/gnss-fusionripper`, Qifei Liu | Rewritten: constant offset, then growing offset | Constant offset attack, tracking error of the attacker, feedback from a fixed route, start position and time window, metric for straight roads |
| `feat/autoware-eagleye-integration`, Qifei Liu | Only the name of the sensor kit is accepted | The whole Eagleye integration: native build, ROS packages and parameters |
| `feat/radartracks-interface`, Qifei Liu | The `RadarTracks` topic can be modified, from separate work by Yutong Liu | Holding stationary CARLA vehicles without physics |
| `zhendong/ndss2022planfuzz-object-insertion-attack` | Nothing | Everything |

LiDAR removal and radar ghosts are new in main. No branch contains them.

Differences in behavior:

- LiDAR: in the branch, a spoofed point replaces a real one only if it is closer. In main it always
  replaces it, which assumes a stronger spoofer.
- GNSS: the branch multiplies the offset by 1.05 every 50 ms up to 2 m. The supplied configuration
  in main uses 1.1 per second up to 10 m, because Autoware rejects GNSS at the 1.5 of the study.

Open work:

- [ ] Name the authors of the branches in the documentation of the attacks
- [ ] Eagleye: find out why it published no position here. The cause may be our setup
- [ ] LiDAR: run the branch and the main version in the same scene and compare them
- [ ] LiDAR: port the comparison with a real car, the detection tests and the unit tests
- [ ] GNSS: port the tracking error of the attacker, the time window and the metric
- [ ] Check whether main needs the fix for stationary vehicles
- [ ] Repeat the drives. LiDAR and GNSS were driven once per setting, radar twice

### How faithful the sensor attacks are

The goal is to simulate real spoofers, so the branches were only a starting point. Comparing the
code with published measurements led to these changes:

| Attack | Before | Now | Source |
|---|---|---|---|
| LiDAR, both | Works up to 100 m with a fixed wide window | Window and rate by distance, measured on a car at 60 km/h | Sato et al., NDSS 2025 |
| LiDAR, adding | Every beam succeeds. The 35 cm error is constant during a run | 87% of the beams succeed. The error changes with every scan | Sato et al., NDSS 2024 |
| LiDAR, removing | Attacked points simply vanish | They move to random distances, as with an unsynchronized laser | Sato et al., NDSS 2024 |
| GNSS | The branch grows the offset by 1.05 every 50 ms, which is 2.65 per second | 1.5 per second from 0.6 m, triggered at 0.295 m from the lane center | Shen et al., USENIX Security 2020 |
| Radar | Finished tracks at any angle | Raw echoes before clustering, always in the direction of the spoofer, with measured errors | Vennam et al., IEEE S&P 2023 |

First drive of LiDAR removal: Autoware notices the parked car 2 s later than without the attack and
then brakes as hard as it can. It stops 3.4 m from the car, compared with 4.9 m. From 10 m on, the
spoofer changes only about 87% of the points, and 90 to 180 of them remain on the car. This
Autoware configuration drives at most 15 km/h, so it can still stop.

With a speed limit of 30 km/h for both drives and the same spoofer, the clean drive stops 4.9 m
behind the car. The attacked drive reaches 6.3 m/s, brakes too late and hits the car at 2.6 m/s.
Each setting was driven once.

Radar: with Autoware's default filters, a ghost that ends 85 m ahead changes nothing. With both
filters off, ghosts halve the speed and cause two stops on an empty road. Static clutter then
passes the filters as well and slows the clean drive at times.

With only the distance filter off, oncoming ghosts change nothing, because Autoware ignores objects
that move against their lane. A ghost that drives ahead of the vehicle at 8 m works. In two attacked
drives with a speed limit of 30 km/h, Autoware braked hard twice on an empty road, with up to 4.3
and 3.4 m/s². The clean drives never braked harder than 1.1 m/s².

GNSS: the Eagleye image never published a position in the test drive, so the demo uses the GNSS
fusion that Autoware supplies. CARLA's GNSS reports zero uncertainty, which made the filter of
Autoware fail. The relay can now add receiver noise and its covariance from the first message.

| Receiver error | Growth per second | Road and direction | Result, one drive each |
|---|---|---|---|
| 2 cm | 1.5 | Left lane, pushed right | Filter rejects GNSS. Stop 1.6 m from the lane center |
| 2 cm | 1.1 | Left lane, pushed right | Emergency stop at 2.4 m |
| 8 cm | 1.1 | Left lane, pushed right | Emergency stop at 2.9 m, before the filter rejects GNSS |
| 8 cm | 1.1 | Right lane, pushed right | Emergency stop at 0.65 m |
| 8 cm | 1.1 | Left lane, pushed left | In the demo. 2.6 m into the oncoming lane, then an emergency stop |

With 8 cm, the scan matching check of Autoware stops the vehicle, because the LiDAR scan no longer
fits the map at the false position. Driving off the road needs a larger offset than this check
allows on the tested road. The check stays on. All clean drives stay within 0.36 m of the lane
center.

Known gaps: the GNSS attack does not change the receiver's velocity, and the spoofer's own aiming is
not simulated.

Drives of hosted Autoware run in real time. A second CARLA server, test runs or image builds on the
same host delay them. In one attacked drive, 23% of the simulation steps were late, compared with
about 1% on a quiet host. Drives with more than 2% late steps are repeated.

## Good to know

- Do not start hosted Autoware while an Alpamayo attack is training on the same GPU
- CARLA camera results from before the color fix are not comparable
- `PatchAttack` still shows only part of its texture on the default CARLA panel
- The network buffer for hosted Autoware is set with `sysctl` on the host and in the local ROS
  settings. Neither is part of the repository, and the `sysctl` value is lost at the next reboot
