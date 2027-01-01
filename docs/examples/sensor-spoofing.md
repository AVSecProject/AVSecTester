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
and the attack removes it from the scans. The removal run raises Autoware's speed limit from
15 km/h to 30 km/h, for the clean drive too. Set the host settings in copies of the simulator
components for [injection](../../configs/simulator/carla_autoware_lidar_attack.yaml) and
[removal](../../configs/simulator/carla_autoware_lidar_attack_30kmh.yaml), then run a copy of
either configuration:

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

## Spoof the GNSS

`GnssSpoofingAttack` follows [FusionRipper][fusionripper]. It first reports a constant sideways
offset. Once the vehicle is off the center of its lane, its localization follows the false
signal, and the attack increases the offset every second until the vehicle leaves the road. See
the [attack component](../../configs/attack/gnss_spoofing.yaml) and the
[options](../reference/python-api.md) of `OffsetProfile`.

In the supplied [GNSS run](../../configs/runs/carla_autoware_gnss_spoofing.yaml), the vehicle
drifts to the left into the oncoming lane. Export the map for the dataset first, as described in
[CARLA maps](../getting-started/installation.md#carla-semantic-maps).

```bash
avsec run configs/runs/carla_autoware_gnss_spoofing.yaml
```

- By default, Autoware localizes with LiDAR and ignores the GNSS position while it drives. The
  supplied [simulator configuration](../../configs/simulator/carla_autoware_gnss_attack.yaml) turns
  on Autoware's own GNSS fusion with the launch argument `use_autoware_pose_covariance_modifier`.
- CARLA's GNSS is exact and reports no uncertainty, which Autoware's filter cannot use.
  [`gnss_position_std_m`](../reference/configuration.md#hosted-carla-driving-systems) adds the error
  of a receiver.
- Autoware rejects a position that is too far from its estimate for the reported uncertainty. An
  offset that grows too fast ends the attack. Choose `growth` for the receiver.
- Autoware still compares the LiDAR scan with its map. When the false position no longer fits, it
  makes an emergency stop. This limits how far the attack can move the vehicle.
- The dataset needs a `map_directory`, so that the attack can measure the offset in the lane.
- The `LaneDeparture` metric of the attack's package reports whether the vehicle left the lanes of
  its direction.

Real spoofing would also change the velocity that the receiver reports. This attack does not.

## Spoof the radar

`RadarSpoofingAttack` adds echoes to the raw detections of a radar, like a device that replays
the radar's signal with a delay. Each `RadarGhost` approaches the vehicle and then keeps its
distance. A radar measures the direction from which a signal arrives, so all ghosts appear in
the direction of the spoofer. The segment's `InsertionTarget` gives its position. See the
[attack component](../../configs/attack/radar_spoofing.yaml).

In the supplied [radar run](../../configs/runs/carla_autoware_radar_spoofing.yaml), the road is
empty and Autoware brakes for the ghost. Build the
[Autoware image with a radar](hosted-autoware.md#add-radar) first and enter its name in the
[simulator configuration](../../configs/simulator/carla_autoware_radar_attack.yaml).

```bash
avsec run configs/runs/carla_autoware_radar_spoofing.yaml
```

Autoware filters radar objects, which decides what a ghost can achieve:

- By default, it ignores objects closer than 80 m. The supplied simulator configuration turns this
  filter off.
- It ignores objects slower than 5.5 m/s. A ghost that keeps its distance moves as fast as the
  vehicle, so it only counts while the vehicle is faster than that.
- It ignores objects that move against the direction of their lane.

`SpoofedEchoes` sets the measurement errors, which default to those of
[mmSpoof](https://wcsng.ucsd.edu/files/mmspoof.pdf).

## Related pages

- [Attacks](../guides/attacks.md) explains sensor actions.
- [Simulators](../guides/simulators.md) lists the topics that an attack can change.

[fusionripper]: https://www.usenix.org/conference/usenixsecurity20/presentation/shen
