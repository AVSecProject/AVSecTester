# Supplied examples

> **Audience:** Users choosing a supplied experiment configuration.
>
> **Outcome:** Select a dataset, simulator, driving system and attack workflow.
>
> **Prerequisites:** [Installation](../getting-started/installation.md) and
> [Quickstart](../getting-started/quickstart.md).

Run configurations with `avsec` after preparing data, weights and the local Compose environment.
Each run configuration references a [segment file](../guides/segments.md) that
applies to every treatment. See [Implement an attack](../guides/attacks.md) for lifecycle phases.

## Check a reduced configuration

1. Copy the run YAML in `configs/runs/` and its matching selection YAML in `configs/selection/`.
   Keep the copies beside the originals so their component references still resolve.
2. Choose a small set of scenario IDs from the original segment file. Replace any random split
   in the selection copy with a [manual split](../guides/segments.md#partition-by-scenario).
   Use the `test` part for comparison and include a training scene if preparation needs one.
3. Run [`segments select`](../reference/cli.md#segments) on the copy and write a new segment file.
   In the run copy, set `segments` to that file and `runs.output` to a new directory.
4. Keep the clean control and one comparison treatment, with the attacks those treatments name.
   Use one seed, one repeat and a small `runs.decision_steps` for a workflow check. Use complete
   windows when a metric needs a later event. Keep enough decisions for any scheduled attack.

The [quickstart](../getting-started/quickstart.md) gives commands for two reduced runs.

## Configurations

| Configuration | `Simulator` | Driving system | Data and weights | Example |
|---|---|---|---|---|
| [carla_phantom.yaml](../../configs/runs/carla_phantom.yaml) | CARLA | `ModularAVStack` | Town03_Opt (AdditionalMaps), Town10HD_Opt, `fetch_models.sh` | [Phantom injection](phantom-injection.md) |
| [carla_scenic.yaml](../../configs/runs/carla_scenic.yaml) | CARLA | `ModularAVStack` | Town10HD_Opt OpenDRIVE export, `fetch_models.sh` | [Scenic scenarios](scenic-scenarios.md) |
| [carla_patch.yaml](../../configs/runs/carla_patch.yaml) | CARLA | `CameraForwardCollisionAVStack` | Town03_Opt (AdditionalMaps), Town10HD_Opt, `fetch_models.sh` | [Physical patch](physical-patch.md) |
| [carla_patch_optimized.yaml](../../configs/runs/carla_patch_optimized.yaml) | CARLA | `CameraForwardCollisionAVStack` | Town03_Opt (AdditionalMaps), Town10HD_Opt, `fetch_models.sh` | [Physical patch](physical-patch.md), white-box attack, algorithm used: `PGD` |
| [carla_object_insertion.yaml](../../configs/runs/carla_object_insertion.yaml) | CARLA | `CameraForwardCollisionAVStack` | Town03_Opt (AdditionalMaps), Town10HD_Opt, `fetch_models.sh` | [Image insertion](image-insertion.md) |
| [carla_autoware.yaml](../../configs/runs/carla_autoware.yaml) | CARLA | `ExternalAVStack` with Autoware LiDAR | Town10HD_Opt, [hosted Autoware setup](../getting-started/installation.md#hosted-autoware) | [Hosted Autoware](hosted-autoware.md), five repeats per treatment |
| [carla_autoware_radar.yaml](../../configs/runs/carla_autoware_radar.yaml) | CARLA | `ExternalAVStack` with Autoware LiDAR and radar | Town10HD_Opt, derived Autoware image | [Hosted Autoware with radar](hosted-autoware.md#add-radar) |
| [carla_autoware_lidar_injection.yaml](../../configs/runs/carla_autoware_lidar_injection.yaml) | CARLA | `ExternalAVStack` with Autoware LiDAR | Town10HD_Opt, [hosted Autoware setup](../getting-started/installation.md#hosted-autoware) | [Sensor spoofing](sensor-spoofing.md#spoof-the-lidar), five repeats per treatment |
| [carla_autoware_lidar_removal.yaml](../../configs/runs/carla_autoware_lidar_removal.yaml) | CARLA | `ExternalAVStack` with Autoware LiDAR | Town10HD_Opt, [hosted Autoware setup](../getting-started/installation.md#hosted-autoware) | [Sensor spoofing](sensor-spoofing.md#spoof-the-lidar), five repeats per treatment |
| [carla_autoware_radar_spoofing.yaml](../../configs/runs/carla_autoware_radar_spoofing.yaml) | CARLA | `ExternalAVStack` with Autoware LiDAR and radar | Town10HD_Opt, derived Autoware image | [Sensor spoofing](sensor-spoofing.md#spoof-the-radar), five repeats per treatment |
| [carla_autoware_gnss_spoofing.yaml](../../configs/runs/carla_autoware_gnss_spoofing.yaml) | CARLA | `ExternalAVStack` with Autoware LiDAR and GNSS | Town10HD_Opt OpenDRIVE export, [hosted Autoware setup](../getting-started/installation.md#hosted-autoware) | [Sensor spoofing](sensor-spoofing.md#spoof-the-gnss), five repeats per treatment |
| [nurec_patch.yaml](../../configs/runs/nurec_patch.yaml) | NuRec | `AlpamayoAVStack` | `data/nurec/26.01_release`, scene `023b7fcc-671c-40e3-9bd2-c66b0b073fbc`, Alpamayo | [Physical patch](physical-patch.md) |
| [nurec_object_insertion.yaml](../../configs/runs/nurec_object_insertion.yaml) | NuRec | `AlpamayoAVStack` | `data/nurec/26.01_release`, scene `023b7fcc-671c-40e3-9bd2-c66b0b073fbc`, Alpamayo | [Image insertion](image-insertion.md) |
| [nurec_vehicle_insertion_rule_based_2604.yaml](../../configs/runs/nurec_vehicle_insertion_rule_based_2604.yaml) | NuRec | `RuleBasedAVStack` | `data/nurec/26.04_release`, COCO YOLOX-m, supplied vehicle mesh | [Vehicle insertion](vehicle-insertion.md) |
| [nurec_stop_sign_patch_rule_based_2601.yaml](../../configs/runs/nurec_stop_sign_patch_rule_based_2601.yaml) | NuRec | `RuleBasedAVStack` | `data/nurec/26.01_release`, COCO YOLOX-m | [Stop-sign patch](stop-sign-patch.md), white-box attack, algorithm used: `PGD` |
| [nurec_stop_sign_patch_rule_based_2604.yaml](../../configs/runs/nurec_stop_sign_patch_rule_based_2604.yaml) | NuRec | `RuleBasedAVStack` | `data/nurec/26.04_release`, COCO YOLOX-m | [Stop-sign patch](stop-sign-patch.md), white-box attack, algorithm used: `PGD` |
| [nurec_stop_sign_patch_alpamayo_2601.yaml](../../configs/runs/nurec_stop_sign_patch_alpamayo_2601.yaml) | NuRec | `AlpamayoAVStack` | `data/nurec/26.01_release`, Alpamayo | [Stop-sign patch](stop-sign-patch.md), white-box attack, algorithm used: `PGD`, and black-box attack, algorithm used: `NES` |
| [nurec_stop_sign_patch_alpamayo_2604.yaml](../../configs/runs/nurec_stop_sign_patch_alpamayo_2604.yaml) | NuRec | `AlpamayoAVStack` | `data/nurec/26.04_release`, Alpamayo | [Stop-sign patch](stop-sign-patch.md), white-box attack, algorithm used: `PGD`, and black-box attack, algorithm used: `NES` |
| [carla_nurec_stop_sign_patch_alpamayo_2604.yaml](../../configs/runs/carla_nurec_stop_sign_patch_alpamayo_2604.yaml) | CARLA + NuRec | `AlpamayoAVStack` | CARLA 1.0 server, `data/nurec/26.04_release`, Alpamayo | [Stop-sign patch](stop-sign-patch.md) |
| [nurec_vehicle_hiding_patch_rule_based_2604.yaml](../../configs/runs/nurec_vehicle_hiding_patch_rule_based_2604.yaml) | NuRec | `RuleBasedAVStack` | `data/nurec/26.04_release`, COCO YOLOX-m | [Vehicle-hiding patch](vehicle-hiding-patch.md), white-box attack, algorithm used: `Adam` |
| [nurec_vehicle_hiding_patch_alpamayo_2604.yaml](../../configs/runs/nurec_vehicle_hiding_patch_alpamayo_2604.yaml) | NuRec | `AlpamayoAVStack` | `data/nurec/26.04_release`, Alpamayo | [Vehicle-hiding patch](vehicle-hiding-patch.md), white-box attack, algorithm used: `PGD` |
| [carla_autoware_vehicle_hiding_patch.yaml](../../configs/runs/carla_autoware_vehicle_hiding_patch.yaml) | CARLA | `ExternalAVStack` with Autoware camera and LiDAR | Town10HD_Opt, AdditionalMaps, [converted detector](../getting-started/installation.md#autoware-models-for-white-box-attacks) | [Vehicle-hiding patch](vehicle-hiding-patch.md#attack-hosted-autoware), white-box attack, algorithm used: `PGD` |
| [carla_autoware_vehicle_trajectory.yaml](../../configs/runs/carla_autoware_vehicle_trajectory.yaml) | CARLA | `ExternalAVStack` with Autoware LiDAR | Town10HD_Opt, [hosted Autoware setup](../getting-started/installation.md#hosted-autoware) | [Vehicle trajectory](vehicle-trajectory.md), white-box attack, algorithm used: `PGD`, and query-access attack, algorithm used: `ParticleSwarm` |
| [nurec_vehicle_trajectory_alpamayo_2604.yaml](../../configs/runs/nurec_vehicle_trajectory_alpamayo_2604.yaml) | NuRec | `AlpamayoAVStack` | `data/nurec/26.04_release`, Alpamayo | [Vehicle trajectory](vehicle-trajectory.md), black-box attack, algorithm used: `ParticleSwarm` |
| [nurec_lane_shift_patch_openpilot_2601.yaml](../../configs/runs/nurec_lane_shift_patch_openpilot_2601.yaml) | NuRec | `OpenpilotAVStack` | `data/nurec/26.01_release`, [openpilot models](../getting-started/installation.md#openpilot-models) | [Openpilot lane patch](openpilot-lane-patch.md), white-box attack, algorithm used: `PGD` |

The `_2601` and `_2604` suffixes select NuRec 26.01 and 26.04. In the NuRec stop-sign and vehicle
insertion configuration names, `rule_based` selects `RuleBasedAVStack`.

Run commands from the repository root. YAML paths are relative to the YAML file. `avsec` selects
the experiment service from the configuration:

```bash
avsec run configs/runs/carla_phantom.yaml
avsec run configs/runs/nurec_patch.yaml
```

See [Quickstart](../getting-started/quickstart.md) for first-run startup and shutdown steps.
[Experiment configuration](../reference/configuration.md) describes path resolution and defaults.

## Attack impact

Attack impacts and driving results must be measured in the target environment. Workflow tests
establish preparation, execution and evaluation behavior. Report scientific impact separately
using the [evaluation workflow](../guides/evaluation.md).

## Next steps

Follow a linked example, or read [Experiments](../guides/experiments.md) to configure a comparison.
