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
| `RadarSpoofingAttack` | Radar | Echoes of ghost objects that approach the vehicle |

Each attack requires its sensor's topic under `modified_topics` in the simulator component. See
[Modify Autoware's messages](../guides/simulators.md#hosted-ros-topics).

## Spoof the LiDAR

In the [injection run](../../configs/runs/carla_autoware_lidar_injection.yaml), Autoware drives
along an empty lane, and the attack adds a car to its scans. In the
[removal run](../../configs/runs/carla_autoware_lidar_removal.yaml), a car is parked in the lane,
and the attack removes it from the scans. Set the host settings in a copy of the
[simulator component](../../configs/simulator/carla_autoware_lidar_attack.yaml), then run a copy
of either configuration:

```bash
avsec run configs/runs/carla_autoware_lidar_injection.yaml
avsec run configs/runs/carla_autoware_lidar_removal.yaml
```

The attack measures the directions of the laser beams in every scan and computes which beams hit
the vehicle. Injection moves the returns of these beams to the surface of the vehicle's mesh, so the
background behind it disappears. Removal affects a window around the vehicle, including the road:

| `VehicleRemoval.pulse_frequency_hz` | Method | Attacked returns |
|---|---|---|
| A frequency, by default 1 MHz | High-frequency removal. The spoofer does not know when the LiDAR fires | Move to random distances along their beams. Some of them leave the sensor's range |
| `null` | Synchronized removal. The spoofer knows when the LiDAR fires | Disappear below the sensor's minimum range |

### What the spoofer can do

`reach` limits a spoof by the distance to the vehicle. The defaults are measurements on a car that
drove at 60 km/h past a spoofer at the roadside:

| Option | Default | Source |
|---|---|---|
| `VehicleInjection.reach` | Window of 3.1° to 10.4°, up to 60 m | [Sato et al., NDSS 2025](https://par.nsf.gov/servlets/purl/10600714), Table XI |
| `VehicleRemoval.reach` | Window of 20°, 87% to 100% of the returns, up to 70 m | The same paper, Table VIII |
| `VehicleRemoval.elevation_width_deg` | 16 | The same paper |
| Rate of `VehicleInjection.reach` | 87% of the beams | [Sato et al., NDSS 2024](https://arxiv.org/abs/2303.10555), the lowest outdoor value in Table III |
| `VehicleInjection.point_error_m`, `scan_error_m` | 0.1, 0.35 | The same paper. Range error of one point, and of all points in one scan |

For a vehicle that stands close to the spoofer, these studies report windows of 80° for injection
and 45° for [synchronized removal](https://arxiv.org/abs/2210.09482). Set another `SpooferReach`
for such a scenario.

### Limits of the simulation

- The spoofer itself is not simulated. The attack assumes that it tracks the LiDAR and stands in
  about the direction of the vehicle.
- The measurements come from other LiDAR models than the 16-channel sensor of the scenario.
- Added points take their intensity from nearby points of the scan.

Every sensor action records the distance to the vehicle and the number of its points before and
after the change.

## Related pages

- [Attacks](../guides/attacks.md) explains sensor actions.
- [Simulators](../guides/simulators.md) lists the topics that an attack can change.
