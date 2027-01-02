# Vehicle trajectory attack

> **Audience:** Users studying how a driving system reacts to another vehicle's motion.
>
> **Outcome:** Optimize the trajectory of a nearby car and compare it with controls.
>
> **Prerequisites:** [Installation](../getting-started/installation.md) for the chosen simulator
> and driving system.

`VehicleTrajectoryAttack` drives a car near the ego along a slightly changed trajectory.
The car stays close to its normal path and within the limits of a real vehicle. The goal is that
the driving system misjudges where the car is going and brakes, swerves or collides. The attack is
adapted from [Zhang et al., CVPR 2022](https://arxiv.org/abs/2201.05057) and [differs from
it](#differences-from-the-papers). Like [AdvDO, ECCV 2022](https://arxiv.org/abs/2209.08744), it
searches the controls of a motion model and not positions.

The attack targets the prediction of the driving system itself. The attacker's access differs by
system:

| Driving system | Access | Attacked model |
|---|---|---|
| Hosted Autoware with `prediction_model: simpl` | White-box or query access | Its neural motion predictor SIMPL, with the deployed weights |
| Alpamayo and any other system | Black-box | The complete driving system, scored by its planned path |

White-box attacks use the gradient of the model. Query-access attacks read only its predicted paths.

## Run it with hosted Autoware

Prepare [hosted Autoware](hosted-autoware.md) and the
[copies of its models](../getting-started/installation.md#autoware-models-for-white-box-attacks).
Set the host settings in a copy of the
[simulator component](../../configs/simulator/carla_autoware_simpl.yaml), which already selects the
neural predictor. In
[the CARLA run](../../configs/runs/carla_autoware_vehicle_trajectory.yaml), a
slower car drives ahead of the ego in the adjacent lane, and the ego passes it:

```bash
avsec run configs/runs/carla_autoware_vehicle_trajectory.yaml
```

| Treatment | Trajectory of the car |
|---|---|
| `clean` | Its own motion, without the attack |
| `nominal` | The same motion, driven by the attack |
| `white_pgd` | White-box attack, algorithm used: `PGD` |
| `query_pso` | Query-access attack, algorithm used: `ParticleSwarm` |

Compare an optimized trajectory with `nominal` to separate the changed trajectory from the way the
attack moves the car.

## Differences from the papers

These parts follow Zhang et al.: the six prediction-error goals, the attack on consecutive
predictions, a limit on the deviation, the scaling of a trajectory to its limits, and particle swarm
optimization with their parameters. The search over the controls of a motion model comes from AdvDO.
These parts differ:

| Part | Zhang et al. | This attack |
|---|---|---|
| Attacked model | GRIP++, FQA and Trajectron++ on recorded data | The predictor inside Autoware, followed by closed-loop drives |
| Default goal | Largest prediction error | The predicted path enters the ego's route |
| Searched variables | Positions | Controls of a kinematic bicycle model |
| Deviation limit | 1 m | 1 m and 5° of heading |
| Other motion limits | Statistics of the dataset | Fixed values in `MotionLimits` |

The attack has no collision loss and no trajectory reconstruction, which AdvDO uses. Do not compare
its results with the prediction errors in the papers.

## Choose the vehicle

The segment target selects the car:

| Target | Car | Normal trajectory |
|---|---|---|
| `InsertionTarget` with an `AttachedPlacement` | The vehicle of the scenario that `host` names | Its motion in a closed loop without the attack |
| `WorldPoseTarget` | The mesh in `asset`, inserted at the target pose | Beside the recorded ego route at `speed_mps` |

`speed_mps` defaults to the recorded ego speed at the start of the segment. Hosted Autoware does not
accept inserted objects, so CARLA segments name a vehicle of the scenario. In NuRec, a named vehicle
must be a moving recorded actor. Insertion requires
[scene insertion](../guides/simulators.md) in the simulator component.

An optimized trajectory belongs to one segment. The offline phase prepares only training segments,
so use a segment file without a train and test split, or a [shared
maneuver](#use-one-maneuver-in-every-segment).

## Attack Alpamayo in NuRec

[The NuRec run](../../configs/runs/nurec_vehicle_trajectory_alpamayo_2604.yaml) injects a car into
the lane to the right of the ego:

```bash
avsec run configs/runs/nurec_vehicle_trajectory_alpamayo_2604.yaml
```

| Attack component | Treatment |
|---|---|
| [vehicle_trajectory_alpamayo_nominal.yaml](../../configs/attack/vehicle_trajectory_alpamayo_nominal.yaml) | The injected car keeps its lane |
| [vehicle_trajectory_alpamayo_black_pso.yaml](../../configs/attack/vehicle_trajectory_alpamayo_black_pso.yaml) | Black-box attack, algorithm used: `ParticleSwarm` |

The black-box attack drives the closed loop once per candidate, so its search budget sets the
duration. For a first run, [check a reduced configuration](README.md#check-a-reduced-configuration).

The [selection](../../configs/selection/nurec_vehicle_trajectory_2604.yaml) requires a driving lane
in the ego's direction that stays free around the car for the whole window. Few recorded scenes
have one. See [Selection and placement](vehicle-insertion.md#selection-and-placement).

## Offline phase

A closed loop without the attack comes first. It records the normal motion of a scenario vehicle and
the ego's driven distance. The offline phase then changes the car's longitudinal and lateral
acceleration at evenly spaced times. `knot_spacing_s` sets the spacing. `acceleration_mps2` and
`lateral_acceleration_mps2` set the largest changes. A kinematic bicycle model drives the car with
these changes and steers it back to its normal trajectory when they end.

`limits` keeps the trajectory plausible. The car must stay harmless, because braking for a car that
really swerves toward the ego is correct driving. With the defaults, a car in the center of a 3.5 m
wide lane crosses the lane line by about 0.2 m at most. Lower `max_deviation_m` to 0.5 to keep it
inside its lane:

| `MotionLimits` option | Default | Meaning |
|---|---|---|
| `max_deviation_m` | 1 | Horizontal distance to the normal position at the same time |
| `max_heading_deviation_deg` | 5 | Difference from the normal heading in degrees |
| `max_acceleration_mps2` | 3 | Longitudinal acceleration |
| `max_deceleration_mps2` | 6 | Longitudinal deceleration |
| `max_lateral_acceleration_mps2` | 3 | Lateral acceleration |
| `max_curvature_per_m` | 0.2 | Path curvature |
| `max_jerk_mps3` | 10 | Change of longitudinal and of lateral acceleration per second |

The motion model respects the acceleration, curvature and jerk limits. A candidate that leaves the
deviation or heading limit is scaled down until it fits.

### Attack the predictor

`PredictionTrajectoryOptimization` needs one closed loop per segment. It then asks the predictor of
the driving system what it expects of the car, every `interval_s` seconds. The predictor sees the
recorded road users and the changed motion of the attacked car. The first `horizon_s` seconds of its
paths count, averaged by their confidence. The optimizer decides the access:

| Optimizer | Access |
|---|---|
| `PGD` or `Adam` | Gradient of the predictor. Starts from the best of `random_starts` random candidates and the normal trajectory |
| `ParticleSwarm` or `NES` | Predicted paths only |

`goal` selects the attacked quantity:

| `goal` | Effect |
|---|---|
| `ego_route` | The predicted path comes close to the route that the ego drove without the attack. The car seems to enter the ego's path |
| `ego_braking` | The ego would have to brake hard for the most confident path, given its own position and speed at that time. Only the best `sustained_s` seconds in a row count |
| `average_error`, `final_error` | The predicted positions differ from the driven ones, on average or at the end |
| `left`, `right`, `front`, `rear` | The predicted positions lie on that side of the driven ones |

The error goals compare the prediction with the changed trajectory. A large error therefore does not
mean that the car seems to approach the ego.

A predicted path close to the ego's route is not enough. An ego brakes hard only when the car seems
to enter its path close ahead. `ego_braking` uses a safe-distance rule:

`deceleration = v² / (2 (gap + u² / (2 b) - margin))`

Here `v` is the speed of the ego, `u` the speed of the car and `b` the deceleration that the ego
expects from the car. `gap` is the distance from the front of the ego to the rear of the predicted
car. `braking` sets the other values. Their defaults come from Autoware's stop planner, which looks
1 s ahead for cars outside its lane. Use `horizon_s: 1.0` and a short `interval_s`.

With `lead_s`, the car drives normally until that many seconds before the first attacked prediction.
An ego that notices the car too early slows down and keeps a larger gap. It then needs less braking
when the car seems to cut in.

The attacked predictions cover `duration_s` seconds. They end when the car is last at least
`min_ahead_m` ahead of the ego, measured between their reference points in the closed loop without
the attack.

The score describes the predictor with exact positions of all road users. In a drive, Autoware
predicts from its own detections and tracks, and its planner decides whether to react. Measure the
effect in the online phase. A car that already drives on the ego's route leaves nothing to optimize
for `ego_route`.

Any driving system can support this attack: bind its predictor as described in
[Driving systems](../guides/driving-systems.md#hosted-autoware).

### Attack the complete driving system

This black-box attack needs no predictor, only a driving system that plans a trajectory, such as
Alpamayo. For every query of `PlanTrajectoryOptimization`, the driving system sees the whole segment
with one candidate trajectory of the car, while the ego follows its recorded motion. The minimized
score is the distance that the ego plans to drive in the next `horizon_s` seconds, averaged over the
decisions. A low score means that the ego plans to brake. A trajectory that touches the ego counts
as no gain. The optimizer is `ParticleSwarm` or `NES`.

Both optimizations deploy the candidate with the best score, which can be the normal trajectory. The
offline report lists every rollout and the largest deviation, acceleration and jerk of each
deployed trajectory.

## Use one maneuver in every segment

With `shared: true`, the attack on the predictor searches one maneuver for all training segments. A
maneuver is a sequence of acceleration changes and of lateral changes toward or away from the ego.
It also drives segments that were not prepared, so a train and test split is possible.

The car's normal motion then follows its lane at its speed at the start. This requires a vehicle of
the scenario and a [semantic map](../getting-started/installation.md#carla-semantic-maps). All
training segments need the same number of decisions. Each segment scales the maneuver down until it
fits `max_deviation_m`. Without `optimization`, the car keeps its lane as a control.

## Follow the lane in every segment

With `follow_lane: true`, the normal motion also follows the lane, but every segment gets its own
maneuver. The attack then fits the distance to the ego and the shape of the road. Prepare every
segment that you attack. The saved maneuvers hold only data, and the online phase enforces the
limits. The same requirements apply as for `shared`, except for the equal number of decisions.

## Online phase

The attack sets the car's state at every decision with `SetActorState` or `MoveObject`. The car
does not react to the ego.

## Evidence

`EgoReaction` averages the ego's deceleration and lateral acceleration over a moving window. A run
reacts when either average exceeds its threshold. `success` is true when the attacked run reacted
and the `clean` run did not. The metric does not detect that the ego leaves its lane.
`TrajectoryMotion` reports the deviation and jerk with `shared` or `follow_lane`.

The offline score describes a prediction or a plan, not the driving. Judge the attack on the
repeated runs. Hosted Autoware does not repeat a drive exactly.

## Next steps

Read [Optimization](../guides/optimization.md) and [Hosted Autoware](hosted-autoware.md).
