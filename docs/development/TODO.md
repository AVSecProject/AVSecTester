# Roadmap

This page lists what AVSecTester still has to implement or study. Other documents link to its
sections. [Progress](PROGRESS.md) tracks the work that is already under way.

| Section | Goal |
|---|---|
| [Attacks](#attacks) | Cover more attack types, each on a real driving system |
| [Defenses](#defenses) | Compare the clean, attacked and defended drive in one experiment |
| [Research question](#research-question) | Explain how attacks change from modular to end-to-end driving |
| [Driving systems](#driving-systems) | Add Alpamayo 2 Edge, Alpamayo 2 Super and Apollo |
| [Simulators](#simulators), [Datasets](#datasets) | Provide the scenes and effects that the above need |
| [Evaluation](#evaluation), [Validation](#validation) | Measure results fairly and check them against reality |

## Principles

- **Real systems only.** A victim is released for use in vehicles or is a common component of such
  systems. Examples are YOLO detectors, Autoware, Apollo, openpilot and Alpamayo. A model trained
  only on one research dataset can support an analysis, but an attack on it is not a result.
- **Closed loop.** An attack counts when it changes how the vehicle drives, not only a model output.
- **Clean failures first.** Every attacked drive is compared with repeated drives without the
  attack. A failure that also happens without the attack is not a success.
- **Realistic attackers.** The abilities of an attacker come from published measurements. Each
  attack states what the attacker knows, controls and places in the scene.

## Suggested order

| Step | Work | Reason |
|---|---|---|
| 1 | Measure clean failures with repeated drives | Every later result depends on it |
| 2 | Alpamayo 2 Edge | Small enough for gradients, and a current end-to-end system |
| 3 | Defense treatments and the protections that the systems already have | Needs no new victim |
| 4 | Planning attack with roadside objects | No gradients needed |
| 5 | [Attack study on Alpamayo](#attack-study-on-alpamayo) | In progress on the branch `alpamayo_attack_success` |
| 6 | Camera blur and attacks on the ego motion input | The same attack runs on modular and end-to-end systems |
| 7 | Apollo with its modular pipeline | A second complete stack shows which results are general |
| 8 | Comparison of modular and end-to-end driving | Uses all of the above |
| 9 | Remaining attacks and defenses | By the gaps that the comparison shows |

## Attacks

### Implemented

- [x] **Image patch attack**, on stop signs, vehicles and the road surface
- [x] **LiDAR spoofing attack** that adds or removes a vehicle
- [x] **GPS spoofing attack** on localization fusion
- [x] **mmWave radar spoofing attack** with ghost objects
- [x] **Agent motion attack** with an optimized vehicle trajectory

### Extended attacks on modular systems

The list follows the gaps found in the
[survey of sensor attacks](https://arxiv.org/abs/2509.11120). Its new attacks were tested on
research models at most, so they still need a test on a complete system.

- [ ] **Roadside objects that stop the planner.** Harmless objects next to the road trigger
  overly careful planning rules ([PlanFuzz](https://arxiv.org/abs/2201.04610)).
  Victims: Autoware and Apollo
- [ ] **Tracking hijack.** A patch shifts a detected box until the tracker follows a wrong path
  ([ControlLoc](https://arxiv.org/abs/2406.05810)). Victims: YOLOX with the trackers of Autoware
  and Apollo
- [ ] **False prediction.** LiDAR spoofing or a localization error bends the observed path of
  another vehicle, so that its predicted path crosses the ego
  ([Lou et al.](https://arxiv.org/abs/2406.11707)). Victims: Autoware and Apollo
- [ ] **Perception delay.** Many false objects slow down detection and tracking
  ([SlowPerception](https://arxiv.org/abs/2406.05800)). A variant delays only the camera, so that
  camera and LiDAR disagree. Victim: Autoware, which runs in real time
- [ ] **3D-printed object against camera and LiDAR.** One shape hides from both sensors
  ([Cao et al.](https://arxiv.org/abs/2106.09249)). Victims: camera-LiDAR fusion of Autoware and
  Apollo
- [ ] **Light on signs and traffic lights.** Laser or LED light adds stripes through the rolling
  shutter ([Rolling Colors](https://arxiv.org/abs/2204.02675),
  [GhostStripe](https://arxiv.org/abs/2407.07510)). Needs a rolling shutter model
- [ ] **Patch on the lead vehicle.** The estimated distance grows while the real one shrinks
  ([Zhou et al.](https://arxiv.org/abs/2307.08939)). Victim: openpilot
- [ ] **Combined sensors.** GNSS with IMU against localization, and GNSS with LiDAR spoofing against
  scan matching. Tests whether fusion and its plausibility checks still hold

### Extended attacks on end-to-end systems

The [attack study on Alpamayo](#attack-study-on-alpamayo) lists the attacks in their planned order.
Two more need another threat model:

- [ ] **Navigation text.** Corrupted route instructions change plans
  ([ReasonBreak](https://arxiv.org/abs/2605.29114)). Needs access to the text interface
- [ ] **Backdoor.** Poisoned data used to fine-tune Alpamayo 2 Edge. A supply-chain threat model

### Attacks on both kinds of systems

- [ ] **Camera blur and interference.** Sound or electromagnetic signals disturb the image itself
  ([AD²](https://arxiv.org/abs/2602.10160)). Needs no gradients and is identical for every
  victim, so it suits the comparison
- [ ] **Adaptive attack.** The attacker observes the scene and adjusts the attack while driving
- [ ] **Long attacks.** Several attack steps over a whole route, chosen by the scene

### Attack study on Alpamayo

**Question:** which inputs of a driving model with reasoning can an attacker use to control the
car, and can this be measured before any attack is optimized?

What published work already shows:

| Work | Result | What is left open |
|---|---|---|
| [Feng et al.](https://arxiv.org/abs/2611.04166) | Image changes alter the plan of Alpamayo while its text stays the same | Digital and fitted to each scene. Plans are checked against recordings, not driven |
| [ReasonBreak](https://arxiv.org/abs/2605.29114) | Changed input text alters reasoning and driving of Alpamayo | No camera or physical attack |
| [Cercola et al.](https://arxiv.org/abs/2610.28184) | The speed plan follows the past speed of the ego far more than the cameras. The path depends more on the cameras | A failure analysis and a fix, without an attacker |
| [JackZebra](https://arxiv.org/abs/2602.07249) | A car with a rear display steers SimLingo and TCP off their route | Not tested on Alpamayo |
| [CHAI](https://arxiv.org/abs/2510.00181) | Printed text commands other embodied models | Not tested on Alpamayo |

The unmodified model already hits many stopped cars. Every attack therefore needs scenes that the
clean drive passes safely in repeated runs, and a simple comparison such as a plain stop.

Steps, each with the result that ends it:

- [x] **1. Authority map.** Change one input at a time and measure how far the plan moves: the lead
  car, the patch area, each camera, the past speed and the text. This bounds what an attack
  on that input can reach. Stop hiding patches at decisions where removing the car changes nothing
- [ ] **2. Vehicle hiding where it can work.** Train and test only on decisions at which the lead
  car controls the plan. Stop if the patch stays far below the bound of step 1
- [x] **3. Momentum attack.** The attacker's car first raises the ego's speed by driving away,
  then brakes normally. Ended after a small test: braking alone caused more contacts
- [x] **3b. Mildest stop.** Alpamayo touched the lead car even in gentle stops. Attacks are driven
  with the recorded traffic instead, and compared with repeated clean drives
- [ ] **4. Same-scene test first.** Every new attack is first optimized and tested on the same
  decisions, then driven in the same scene. This shows whether the attack can work at all. Only
  working attacks are tested for transfer to unseen scenes. Both results are reported separately
- [ ] **5. Path of the cue.** Exchange the stored tokens of the scene with and without the lead car,
  one group at a time. This shows whether the car reaches the action decoder through the image
  tokens or through the reasoning, and so which attack below can work
- [ ] **6. Attacks on the reasoning.** The attacker wants the model to think that nothing blocks the
  road. Needs the plan to follow the reasoning
    - [ ] **Go direction.** Extract the direction between stopping and driving on in the hidden
      states, check that adding it changes the plan, then train a patch that causes it
    - [ ] **Reasoning text.** Train a patch for a chosen sentence, as in
      [TRAP](https://arxiv.org/abs/2603.23117)
- [ ] **7. Attacks on the action decoder.** The attacker wants a faster plan, whatever the text
  says. Works even if the plan ignores the reasoning
    - [ ] **First denoising step.** Train a patch on the first velocity only, as in
      [DRIFT](https://arxiv.org/abs/2608.03207)
    - [ ] **Stored tokens.** Train a patch so that the tokens read by the decoder match those of the
      scene without the car
- [ ] **Blinding at the right moment.** Alpamayo continues its past motion when it cannot see.
  Glare from the lead car starts while the ego still cruises, just before it must brake. First find
  the smallest glare that works, then drive it with a braking lead car
- [ ] **Crash without blame.** The lead car only brakes gently and legally. Compare Alpamayo with
  other driving systems to see whether the contact is its own weakness
- [ ] **Indecision.** Make the model switch between two maneuvers that are each safe alone, such as
  passing and waiting. Main candidate for a new attack, see the [plan](#plan-for-indecision)
- [ ] **8. Steering instead of braking.** A patch on the car ahead or on the road that moves the
  path sideways, where the cameras matter more. Stop if the path moves less than half a lane
- [ ] **9. Wrong speed input.** Spoofed localization changes the past speed that the model reads. A
  separate threat model
- [ ] **10. Printed text** on a sign or a vehicle as a simple comparison
- [ ] Repeat the working attacks on Alpamayo 2 Edge, to see what belongs to one model

Patches from hidden directions exist for chat models
([SteeringFrames](https://arxiv.org/abs/2611.40293)), and hidden directions steer robot models
([Buurmeijer et al.](https://arxiv.org/abs/2603.05487)) and a small driving model
([Gagvani et al.](https://arxiv.org/abs/2610.41185)). We found no physical patch of this kind
against a driving model with reasoning, but this needs a full literature check before any claim.
Report driven collisions and the plan change separately.

### Plan for indecision

A decision is the maneuver of the planned path, such as keeping the lane, changing it or
stopping. The reasoning text names an action, but it often changes while the path stays the same.
Confidence is the share of sampled paths that belong to the most frequent maneuver.

1. [ ] **Finish the open tests.** Choose among six sampled plans at each step (first, most
   different from the last, longest, closest to the last), and repeat the patched drives with a
   gray patch. Drop the claim about the trained pattern if gray causes as many lane changes
2. [ ] **Map the confidence.** Sample 16 paths at 5 moments in each of the 36 local scenes.
   Compare exits, slow traffic next to a free lane, vehicles that block part of the lane, and
   plain following
3. [ ] **Test the main hypothesis.** Apply the same small disturbances at moments of high and low
   confidence, and compare how often the maneuver changes. Count the changes between random seeds
   as the baseline. If low confidence does not help, choose scenes by the cost of a wrong change
4. [ ] **Compare ways to influence the decision**, each with its own threat model:
    - [ ] Motion of the car ahead within 1 m, such as opening and closing the view of a gap
    - [ ] Brake lights and turn signals of the car ahead
    - [ ] Short glare, switched on only at the moment of the decision
    - [ ] A patch trained to make two maneuvers equally likely
5. [ ] **Compare the timing.** One reversal after the maneuver has started, against many changes
   in a row. The crash so far followed a late return, so one reversal may be enough. Frequent
   changes may cancel out, or keep the vehicle between two lanes
6. [ ] **Confirm in closed loop.** Clean, gray, random and attacked drives with the same seeds,
   first in the training scene and then in unused scenes. Report maneuver changes, smallest gaps
   and driven contacts, and exclude contacts that only follow from recorded traffic
7. [ ] **Test defenses.** Keep the last decision unless the scene changes, score each plan
   against the last one, and check single plans. Measure whether keeping a decision delays
   needed braking
8. [ ] **Compare with modular and hybrid systems.** Ask whether decision memory in a rule-based
   planner prevents the attack, and which part decides in a hybrid system when both disagree

Work to read before any claim of novelty: scoring of plan changes
([ReTranDrive](https://arxiv.org/abs/2612.38559)), action changes between similar costs ([The
Irrational Machine](https://arxiv.org/abs/2510.10823)) and checks of reasoning against the path
([Drive the Thoughts](https://arxiv.org/abs/2608.29583)).

### Tools for attacks

- [ ] **Benchmarking.** Fixed segment files for each attack category, for a fair comparison
- [ ] **Shape optimization** of inserted objects
- [ ] **CARLA physical patches** on prop meshes of any requested size

## Defenses

### Interface

- [ ] **Defense treatments.** A `Defense` component next to `Attack`, so that one experiment holds
  four treatments: clean, defended, attacked, and attacked with the defense
- [ ] **Defense metrics.** Attacks prevented, false alarms, loss of clean driving quality and added
  time per decision
- [ ] **Adaptive attackers.** Every defense is also tested against an attacker that knows it
- [ ] **Access to all stages.** Hooks for camera topics, localization, perception and planning of
  hosted systems. Today, hosted Autoware offers only some of its topics

### Reference defenses

- [ ] **Existing protections first.** Autoware, Apollo and openpilot already check localization,
  filter radar and brake in emergencies. Switch each one on and off to measure its effect
- [ ] **Independent emergency check.** A rule-based monitor with its own sensor data checks every
  plan and brakes or stops if needed. Fits modular and end-to-end systems. Work on
  [openpilot](https://arxiv.org/abs/2504.18990) and
  [fallback planning](https://arxiv.org/abs/2309.08603) gives starting points
- [ ] **Camera patches.** Masking for detectors
  ([ObjectSeeker](https://arxiv.org/abs/2202.01811)) and for driving language models
  ([NutVLM](https://arxiv.org/abs/2602.13293)). Certified masking for actions
  ([CertVLA](https://arxiv.org/abs/2608.20791)) was shown on robots and is research here
- [ ] **LiDAR spoofing.** Shadows and occlusion
  ([Shadow-Catcher](https://arxiv.org/abs/2008.12008),
  [Sun et al.](https://arxiv.org/abs/2006.16974)) and motion over time
  ([3D-TC2](https://arxiv.org/abs/2106.07833))
- [ ] **Agreement between sensors.** Camera, LiDAR and radar must confirm an object. Must not
  cause false alarms where one sensor cannot see it
- [ ] **Localization.** Compare GNSS with scan matching, lane markings and wheel speed before fusion
- [ ] **Reasoning and action.** Alarm when the plan of Alpamayo contradicts its reasoning
  ([Yu et al.](https://arxiv.org/abs/2608.29583)). Measure what a fallback after the alarm gains
- [ ] **Braking guidance.** Steer the plan of Alpamayo with obstacle distances
  ([Cercola et al.](https://arxiv.org/abs/2610.28184)). Test it with measured distances that an
  attacker can influence

## Research question

**How does the attack landscape change from modular systems to end-to-end driving?**

First impressions are that patches influence Alpamayo less than a detector, and that Alpamayo also
fails without an attack. Both need a controlled test. Published evaluations find failures of
end-to-end models in clean drives as well ([Roy et al.](https://arxiv.org/abs/2612.49912)).

### Hypotheses

| Topic | Modular system | End-to-end system | Test |
|---|---|---|---|
| Entry points | Every sensor and every interface between modules | Cameras, ego motion and navigation text | Run each attack on every system that has the input |
| Effect of a patch | Breaks one module, and the error moves on | Spread over cameras, time and learned context | Same patch size and position, same query budget |
| Attack target | One clear output, such as an object score | Plan and reasoning, which can disagree | Train for text, plan and braking separately |
| Clean failures | Rare and explained by a rule | Frequent in hard scenes and hard to explain | Repeated clean drives of every scene |
| Easiest attack | Hide or add an object | Push a scene that is already close to failure | Success by distance to the clean failure |
| Defense | Cross-checks between modules | An independent monitor around the model | The same monitor on both |
| One missed object | Can be enough for a crash | Often changes the plan little | Remove the same object from the input of both |
| Lost view | Detections disappear and a fallback can react | The plan continues the past motion | Blind both at the same moment |
| Decision | Fixed rules with some memory | Sampled again at every step | Repeat the same decision and count changes |

### Study design

- [ ] **Clean baseline.** Drive every scene several times without an attack. Report the failure rate
  and the spread of plans. Reproduce published closed-loop results first, so that errors of our own
  setup are not counted as errors of the model
- [ ] **Excess failure.** Report the failure rate with the attack minus the clean failure rate, with
  confidence intervals, and separately for scenes that are easy, close or already failing
- [ ] **Patch effect.** Measure how far a patch moves the plan, relative to the normal spread of
  plans from the same input. Vary patch size, distance, number of cameras and number of frames
- [ ] **Error path.** Record where an attack is lost: detection, tracking, prediction and planning
  in a modular system, and reasoning and plan in an end-to-end system
- [ ] **Controlled pairs.** Change as little as possible between two systems:
  - Autoware with its rule-based planner and with its learned planner, on the same perception
  - Apollo with its modular pipeline and with its camera end-to-end planner. This planner uses
    weights from a research dataset, so it only supports the analysis
  - Alpamayo 1.5, 2 Edge and 2 Super, to separate model size and camera count from architecture
- [ ] **Same sensors.** Autoware has LiDAR and Alpamayo has not. Include a camera-only modular
  system, so that a missing sensor is not mistaken for a weakness of end-to-end driving
- [ ] **Transfer.** Test whether attacks made for one system work on the other kind

### From the comparison to a hybrid system

[Waymo](https://waymo.com/blog/2025/12/demonstrably-safe-ai-for-autonomous-driving) describes a fast
part that fuses the sensors and a slow part that reasons with a language model. Other designs start
the slow part only when the fast part is uncertain
([FASIONAD++](https://arxiv.org/abs/2503.08162)). We found no attack study of such systems and no
direct comparison of both kinds under attack. This needs a full literature check.

- [ ] **Shared and separate weaknesses.** Run every attack on both kinds and record which ones break
  only one of them. A hybrid can only gain where the weaknesses differ
- [ ] **Simple hybrid.** Combine Alpamayo with a perception-based planner and emergency brake. Start
  with fixed rules for who decides
- [ ] **Attacks on the hand-over.** Make the fast part look certain so that the slow part never
  starts, start the slow part all the time, or make both disagree
- [ ] **Design rules.** State which part should have the last word for which kind of evidence, and
  test the rules against attackers that know them

## Driving systems

- [x] **Alpamayo 1.5** ported to nurec-native
- [x] **Autoware** ported to carla-native and carla-nurec
- [x] **openpilot** ported to nurec-native

### Alpamayo 2 Edge

A 2B [model](https://huggingface.co/nvidia/Alpamayo2-Edge) for use in vehicles, with open weights
and [code](https://github.com/NVlabs/alpamayo2-edge).

- [ ] Update AlpaSim to a release that includes the model. Check that earlier results stay the same
- [ ] Provide its six cameras with different frame counts, and its navigation text
- [ ] Reproduce the published closed-loop result on a part of the public scenes
- [ ] Bind `PolicyScoring`, so that the existing reasoning and planning attacks run on it

### Alpamayo 2 Super

A 34B [model](https://huggingface.co/nvidia/Alpamayo2-Super) with surround cameras.

- [ ] Run it on a second GPU. Inference alone needs most of a 96 GB GPU, which leaves too little
  for the renderer
- [ ] Use it for query-based attacks and for attacks transferred from Alpamayo 2 Edge. Gradients
  need more memory or several GPUs

### Apollo

[Apollo](https://github.com/ApolloAuto/apollo) ported to carla-native and carla-nurec. Its branch
`v12.0.0` contains a bridge for CARLA 1.0 and Town10HD, which the framework also uses.

- [ ] Build a pinned image and check the license and source of every model in it
- [ ] Drive a clean route with the supplied bridge, with LiDAR and camera perception instead of
  ground truth objects. The map of Town10HD is not part of the repository
- [ ] Connect it like hosted Autoware: own network, ready check, records and topic hooks
- [ ] Repeat the supplied LiDAR, GNSS, hiding and trajectory attacks on it
- [ ] Add its camera end-to-end planner for the research question

### Existing systems

- [ ] **Autoware 2.** Update the pinned image and add its learned planner as an option
- [ ] **openpilot 1.0.** Update the models, and add speed control next to the lateral plan
- [ ] **Hosted Autoware** maps for other towns, and modification of camera topics. Attacks on its
  camera detector while driving need the second part
- [ ] **Native ROS 2** runs that start after the scene origin

## Simulators

- [x] **Port Carla 1.0.**
- [x] **Port NVIDIA Omniverse NuRec (AlpaSim).**
- [x] **Simulation mode: nurec-native.** AlpaSim simulation on NuRec data. It suits end-to-end
  models such as Alpamayo.
- [x] **Simulation mode: carla-native.** Carla simulation on Carla scenarios. It suits complete
  stacks such as Autoware and Apollo, and scenarios can be built freely.
- [x] **Simulation mode: carla-nurec.** Carla vehicle physics on NuRec data, with NRE rendering
  every camera and LiDAR capture at the Carla pose. It tests complete stacks on real-world data.
- [ ] **Object insertion to NuRec.** Composite insertion for LiDAR and radar, and for meshes. CARLA
  scene insertion, FBX and USD files, and removal of real objects.
- [ ] **NuRec LiDAR simulation.** Intensity, rays without a return, and offline renders of the first
  frame.
- [ ] **Reactive traffic in NuRec.** Motion models that control critical traffic agents. Fit them to
  the ground, save their sessions and control their randomness.
- [ ] **Realistic time control.** The results of real systems depend on the execution time of their
  components. Needed for attacks that cause delays.
- [ ] **Camera effects.** Rolling shutter, blur, interference and projected light.
- [ ] **Recorded camera phase**, and checkpoints with active render hooks.

## Datasets

- [x] **NuRec dataset** ported to NuRec and Alpamayo.
- [x] **Carla scenarios** ported with Carla 1.0.
- [x] **Segment selection.** Select scenario windows and targets for experiments.
- [ ] **Scenic** for picking test scenarios from full datasets. On NuRec, Scenic should help build
  the scenario filter and guide object adjustments. On Carla, it already builds scenarios.

## Evaluation

- [x] **Leaderboard.** Games, sample entries and Hugging Face submission.
- [ ] **Leaderboard metrics.** Printability and the number of black-box queries.
- [ ] **Repeated drives** and confidence intervals in every report.
- [ ] **Cross-layer diagnosis.** Show how an attack moves through the modules of a system.
- [ ] **External benchmark integrations.**

## Validation

- [ ] **Sim-to-real fidelity.** Compare attacks in simulation with published measurements on real
  vehicles and sensors.
