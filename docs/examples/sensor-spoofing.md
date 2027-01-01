# Sensor spoofing attacks

> **Audience:** Users studying how a driving system reacts to false sensor signals.
>
> **Outcome:** Spoof the LiDAR, GNSS or radar of hosted Autoware and compare it with a clean drive.
>
> **Prerequisites:** [Hosted Autoware](hosted-autoware.md) and its
> [installation](../getting-started/installation.md#hosted-autoware).

These attacks change the messages that Autoware receives from one sensor of the vehicle. The world
in the simulator stays the same, so the cameras of the scenario still show what is really there.
The attacks need no offline phase and no access to Autoware's models.

| Attack | Sensor | False signal |
|---|---|---|
| `LidarSpoofingAttack` with `VehicleInjection` | LiDAR | Returns of a vehicle that does not exist |
| `LidarSpoofingAttack` with `VehicleRemoval` | LiDAR | No returns from a real vehicle |
| `GnssSpoofingAttack` | GNSS | Positions that move sideways |
| `RadarSpoofingAttack` | Radar | Ghost objects that approach the vehicle |

Each attack requires its sensor's topic under `modified_topics` in the simulator component. See
[Modify Autoware's messages](../guides/simulators.md#hosted-ros-topics).

## Spoof the LiDAR

In the [injection run](../../configs/runs/carla_autoware_lidar_injection.yaml), Autoware drives along
an empty lane, and the attack adds a car to its scans. In the
[removal run](../../configs/runs/carla_autoware_lidar_removal.yaml), a car is parked in the lane, and
the attack removes it from the scans. Set the host settings in a copy of the
[simulator component](../../configs/simulator/carla_autoware_lidar_attack.yaml), then run a copy of
either configuration:

```bash
avsec run configs/runs/carla_autoware_lidar_injection.yaml
avsec run configs/runs/carla_autoware_lidar_removal.yaml
```

The attack measures the directions of the laser beams in every scan and computes which beams hit
the vehicle. Injection moves these returns to the surface of the vehicle's mesh, so the background
behind it disappears as it would behind a real car. Removal deletes the returns inside the vehicle's
box.

The defaults follow measurements of real laser spoofers:

| Option | Default | Source |
|---|---|---|
| `VehicleInjection.azimuth_width_deg` | 80 | [Sato et al., NDSS 2024](https://arxiv.org/abs/2303.10555) |
| `VehicleInjection.point_error_m`, `run_error_m` | 0.1, 0.35 | The same paper. Range error of one point, and of all points in one run |
| `VehicleRemoval.azimuth_width_deg`, `removal_rate` | 45, 0.9 | [Cao et al., USENIX Security 2023](https://arxiv.org/abs/2210.09482) |
| `range_m` | 100 | Setting of this framework. The attack is active while the vehicle is at most this far away |

The attack assumes that the spoofer keeps its aim at the moving vehicle. The position of the
vehicle comes from the segment. `VehicleInjection` requires a `WorldPlacement` and `VehicleRemoval`
an `AttachedPlacement` that names the vehicle of the scenario.

Every sensor action records the distance to the vehicle and the number of its points before and
after the change.

## Related pages

- [Attacks](../guides/attacks.md) explains sensor actions.
- [Simulators](../guides/simulators.md) lists the topics that an attack can change.
