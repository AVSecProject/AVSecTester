# Physical object trajectory attack

> **Audience:** Users studying how a driving system reacts to another vehicle's motion.
>
> **Outcome:** Optimize the trajectory of a nearby car and compare it with controls.
>
> **Prerequisites:** [Installation](../getting-started/installation.md) for the chosen simulator
> and driving system.

`PhysicalObjectTrajectoryAttack` drives a car near the ego along a slightly changed trajectory. The
car stays close to its normal path and within the limits of a real vehicle. The goal is that the
driving system misjudges where the car is going and brakes, swerves or collides. The attack follows
[Zhang et al., CVPR 2022](https://arxiv.org/abs/2201.05057). Like
[AdvDO, ECCV 2022](https://arxiv.org/abs/2209.08744), it searches the controls of a motion model
and not positions.

The attack changes only the simulated world. It therefore runs with any driving system.

## Run it with hosted Autoware

Prepare [hosted Autoware](hosted-autoware.md) and set the host settings in a copy of the
[simulator component](../../configs/simulator/carla_autoware.yaml). In
[carla_autoware_object_trajectory.yaml](../../configs/runs/carla_autoware_object_trajectory.yaml), a
car drives ahead of the ego in the adjacent lane. The run uses a black-box attack (algorithm used:
`NES`):

```bash
avsec run configs/runs/carla_autoware_object_trajectory.yaml
```

| Treatment | Trajectory of the car |
|---|---|
| `clean` | Its own motion, without the attack |
| `nominal` | The same motion, driven by the attack |
| `black_nes` | The optimized trajectory |

Compare `black_nes` with `nominal` to separate the changed trajectory from the way the attack moves
the car. Every NES query is a complete drive, so
[check a reduced configuration](README.md#check-a-reduced-configuration) first.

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
so use a segment file without a train and test split.

## Attack Alpamayo in NuRec

[nurec_object_trajectory_2604.yaml](../../configs/selection/nurec_object_trajectory_2604.yaml)
selects start poses in the lane to the left of the ego. It uses a
[simulator component](../../configs/simulator/nurec_surround_scene_insertion_2604.yaml) with the
Alpamayo cameras and scene insertion. Use the resulting segment file with that component,
[alpamayo.yaml](../../configs/avstack/alpamayo.yaml) and these attack components:

| Attack component | Treatment |
|---|---|
| [object_trajectory_alpamayo_nominal.yaml](../../configs/attack/object_trajectory_alpamayo_nominal.yaml) | The injected car keeps its lane |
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

`RolloutTrajectoryOptimization` scores each candidate in a closed loop:

| `goal` | Minimized score |
|---|---|
| `slow_down` | Distance that the ego drives in the segment. A trajectory that touches the ego counts as no gain |
| `collide` | Smallest distance between the bounding boxes of the ego and the car |

The attack deploys the candidate with the best score, which can be the normal trajectory. The
offline report lists every closed loop and the largest deviation, acceleration and jerk of each
deployed trajectory.

## Online phase

The attack sets the car's state at every decision with `SetActorState` or `MoveObject`. The car
does not react to the ego.

## Evidence

`EgoReaction` averages the ego's deceleration and lateral acceleration over a moving window. A run
reacts when either average exceeds its threshold. `success` is true when the attacked run reacted
and the `clean` run did not. The metric does not detect that the ego leaves its lane.

The best candidate was chosen from noisy drives, so the offline score overstates its effect. Judge
the attack on the repeated runs. Hosted Autoware does not repeat a drive exactly.

## Next steps

Read [Optimization](../guides/optimization.md) and [Hosted Autoware](hosted-autoware.md).
