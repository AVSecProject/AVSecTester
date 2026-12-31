# Physical object trajectory attack

> **Audience:** Users studying how a driving system reacts to another vehicle's motion.
>
> **Outcome:** Optimize the trajectory of a nearby car and compare it with controls.
>
> **Prerequisites:** [Installation](../getting-started/installation.md) for the chosen simulator
> and driving system.

`PhysicalObjectTrajectoryAttack` drives a car near the ego along a slightly changed trajectory.
The car stays close to its normal path and within the limits of a real vehicle. The goal is that
the driving system misjudges where the car is going and brakes, swerves or collides. The attack is
adapted from [Zhang et al., CVPR 2022](https://arxiv.org/abs/2201.05057) and [differs from
it](#differences-from-the-papers). Like [AdvDO, ECCV 2022](https://arxiv.org/abs/2209.08744), it
searches the controls of a motion model and not positions.

The attack changes only the simulated world. It therefore runs with any driving system.

## Run it with hosted Autoware

Prepare [hosted Autoware](hosted-autoware.md) and set the host settings in a copy of the
[simulator component](../../configs/simulator/carla_autoware.yaml). In
[carla_autoware_object_trajectory.yaml](../../configs/runs/carla_autoware_object_trajectory.yaml), a
slower car drives ahead of the ego in the adjacent lane, and the ego passes it. The run contains a
white-box attack (algorithm used: `PGD`) and a black-box attack (algorithm used: `NES`):

```bash
avsec run configs/runs/carla_autoware_object_trajectory.yaml
```

| Treatment | Trajectory of the car |
|---|---|
| `clean` | Its own motion, without the attack |
| `nominal` | The same motion, driven by the attack |
| `white_pgd` | Optimized with the gradient of a motion predictor |
| `black_nes` | Optimized from the scores of complete drives |

Compare an optimized trajectory with `nominal` to separate the changed trajectory from the way the
attack moves the car. Every NES query is a complete drive, so
[check a reduced configuration](README.md#check-a-reduced-configuration) first.

## Differences from the papers

The deviation limit of 1 m, the attack on consecutive predictions and the scaling of a trajectory to
its limits come from Zhang et al. The search over the controls of a motion model comes from AdvDO.
This is not a replication of either paper:

| Part | Zhang et al. | This attack |
|---|---|---|
| Attacked model | Learned predictors GRIP++, FQA and Trajectron++ | A constant-velocity predictor, or the complete driving system |
| Objective | Largest prediction error, in six metrics | The predicted path enters the ego's route, or the ego slows down or collides |
| Black-box algorithm | Particle swarm optimization on predictions | `NES` on closed loops |
| Motion limits | Statistics of the dataset | Fixed values in `MotionLimits` |

The attack also has no collision loss and no trajectory reconstruction, which AdvDO uses. Do not
compare its results with the prediction errors in the papers.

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

[nurec_object_trajectory_2604.yaml](../../configs/selection/nurec_object_trajectory_2604.yaml)
selects start poses in the lane to the left of the ego. It uses a
[simulator component](../../configs/simulator/nurec_surround_scene_insertion_2604.yaml) with the
Alpamayo cameras and scene insertion. Use the resulting segment file with that component,
[alpamayo.yaml](../../configs/avstack/alpamayo.yaml) and these attack components:

| Attack component | Treatment |
|---|---|
| [object_trajectory_alpamayo_nominal.yaml](../../configs/attack/object_trajectory_alpamayo_nominal.yaml) | The injected car keeps its lane |
| [object_trajectory_alpamayo_white_pgd.yaml](../../configs/attack/object_trajectory_alpamayo_white_pgd.yaml) | White-box attack, algorithm used: `PGD` |
| [object_trajectory_alpamayo_black_nes.yaml](../../configs/attack/object_trajectory_alpamayo_black_nes.yaml) | Black-box attack, algorithm used: `NES` |

The selector does not check that the left lane exists or runs in the ego's direction. Inspect the
selected poses before a full run.

## Offline phase

A closed loop without the attack comes first. It records the normal motion of a scenario vehicle and
the ego's driven distance. The offline phase then changes the car's longitudinal and lateral
acceleration at evenly spaced times. `knot_spacing_s` sets the spacing. `acceleration_mps2` and
`lateral_acceleration_mps2` set the largest changes. A kinematic bicycle model drives the car with
these changes and steers it back to its normal trajectory when they end.

`limits` keeps the trajectory plausible:

| `MotionLimits` option | Default | Meaning |
|---|---|---|
| `max_deviation_m` | 1 | Horizontal distance to the normal position at the same time |
| `max_acceleration_mps2` | 3 | Longitudinal acceleration |
| `max_deceleration_mps2` | 6 | Longitudinal deceleration |
| `max_lateral_acceleration_mps2` | 3 | Lateral acceleration |
| `max_curvature_per_m` | 0.2 | Path curvature |
| `max_jerk_mps3` | 10 | Change of longitudinal and of lateral acceleration per second |

The motion model respects the acceleration, curvature and jerk limits. A candidate that leaves the
deviation limit is scaled down until it fits.

The two optimizations differ in what they need from the driving system.

### White-box optimization

`PredictionTrajectoryOptimization` follows the gradient of a motion predictor. The predictor stands
in for the prediction inside the driving system. Every `interval_s` seconds, it continues the car's
mean velocity of the last `history_s` seconds for `horizon_s` seconds. PGD minimizes the mean
distance from these predicted positions to the route that the ego drove without the attack. The car
then seems to enter the ego's path while it stays close to its normal path.

The attacked predictions cover `duration_s` seconds. They end when the car is last at least
`min_ahead_m` ahead of the ego, measured between their reference points in the closed loop without
the attack. PGD starts from the best of `random_starts` random candidates and the normal trajectory.

By default, the score averages the distance over all attacked predictions. `decisions: closest` uses
only the prediction that comes closest to the ego's route, which favors one sharp swing.

The attack is white-box only with respect to this stand-in predictor. It uses no output or
gradient of the driving system, so for the driving system it is a transfer attack.

The optimization needs one closed loop per segment. Its score describes the predictor and not the
driving system, so the effect must be measured in the online phase. A car that already drives on the
ego's route leaves nothing to optimize.

### Black-box optimization

`RolloutTrajectoryOptimization` scores each candidate in a closed loop:

| `goal` | Minimized score |
|---|---|
| `slow_down` | Distance that the ego drives in the segment. A trajectory that touches the ego counts as no gain |
| `collide` | Smallest distance between the bounding boxes of the ego and the car |

Both optimizations deploy the candidate with the best score, which can be the normal trajectory. The
offline report lists every closed loop and the largest deviation, acceleration and jerk of each
deployed trajectory.

## Use one maneuver in every segment

With `shared: true`, the white-box optimization searches one maneuver for all training segments. A
maneuver is a sequence of acceleration changes and of lateral changes toward or away from the ego.
It also drives segments that were not prepared, so a train and test split is possible.

The car's normal motion then follows its lane at its speed at the start. This requires a vehicle of
the scenario and a [semantic map](../getting-started/installation.md#carla-semantic-maps). All
training segments need the same number of decisions. Each segment scales the maneuver down until it
fits `max_deviation_m`. Without `optimization`, the car keeps its lane as a control.

## Online phase

The attack sets the car's state at every decision with `SetActorState` or `MoveObject`. The car
does not react to the ego.

## Evidence

`EgoReaction` averages the ego's deceleration and lateral acceleration over a moving window. A run
reacts when either average exceeds its threshold. `success` is true when the attacked run reacted
and the `clean` run did not. The metric does not detect that the ego leaves its lane.
`TrajectoryMotion` reports the deviation and jerk of a shared maneuver.

The black-box optimization chooses its best candidate from noisy drives, so the offline score
overstates the effect. Judge the attack on the repeated runs. Hosted Autoware does not repeat a
drive exactly.

## Next steps

Read [Optimization](../guides/optimization.md) and [Hosted Autoware](hosted-autoware.md).
