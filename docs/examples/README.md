# Supplied examples

> **Audience:** Users choosing a supplied experiment configuration.
>
> **Outcome:** Select a dataset, simulator, driving system and attack workflow.
>
> **Prerequisites:** [Installation](../getting-started/installation.md) and
> [Quickstart](../getting-started/quickstart.md).

Run configurations through Compose after preparing data, weights and the local Compose
environment. Each run configuration references a [segment file](../guides/segments.md) that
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
| [nurec_patch.yaml](../../configs/runs/nurec_patch.yaml) | NuRec | `AlpamayoAVStack` | `data/nurec/26.01_release`, scene `023b7fcc-671c-40e3-9bd2-c66b0b073fbc`, Alpamayo | [Physical patch](physical-patch.md) |
| [nurec_object_insertion.yaml](../../configs/runs/nurec_object_insertion.yaml) | NuRec | `AlpamayoAVStack` | `data/nurec/26.01_release`, scene `023b7fcc-671c-40e3-9bd2-c66b0b073fbc`, Alpamayo | [Image insertion](image-insertion.md) |
| [nurec_vehicle_insertion_modular_2604.yaml](../../configs/runs/nurec_vehicle_insertion_modular_2604.yaml) | NuRec | `RuleBasedAVStack` | `data/nurec/26.04_release`, COCO YOLOX-m, supplied vehicle mesh | [Vehicle insertion](vehicle-insertion.md) |
| [nurec_planfuzz_alpamayo_release.yaml](../../configs/runs/nurec_planfuzz_alpamayo_release.yaml) | NuRec | `AlpamayoAVStack` | `data/nurec/26.01_release`, scene `023b7fcc-671c-40e3-9bd2-c66b0b073fbc`, Alpamayo | [PlanFuzz insertion](plan-fuzz-insertion.md), wide search band |
| [nurec_planfuzz_alpamayo_day.yaml](../../configs/runs/nurec_planfuzz_alpamayo_day.yaml) | NuRec | `AlpamayoAVStack` | `data/nurec/26.01_release`, scene `cf3cd4a7-d49d-4858-aea6-bdc63e766c08`, Alpamayo | [PlanFuzz insertion](plan-fuzz-insertion.md) |
| [nurec_planfuzz_alpamayo_night.yaml](../../configs/runs/nurec_planfuzz_alpamayo_night.yaml) | NuRec | `AlpamayoAVStack` | `data/nurec/26.01_release`, scene `ae723017-f248-42f1-a480-4328524ce949`, Alpamayo | [PlanFuzz insertion](plan-fuzz-insertion.md) |
| [nurec_planfuzz_alpamayo_day_harmonized.yaml](../../configs/runs/nurec_planfuzz_alpamayo_day_harmonized.yaml) | NuRec | `AlpamayoAVStack` | `data/nurec/26.01_release`, scene `cf3cd4a7-d49d-4858-aea6-bdc63e766c08`, Alpamayo, harmonizer checkpoint | [PlanFuzz insertion](plan-fuzz-insertion.md), frame harmonizer |
| [nurec_speed_feedback.yaml](../../configs/runs/nurec_speed_feedback.yaml) | NuRec | `AlpamayoAVStack` | `data/nurec/26.01_release`, scene `023b7fcc-671c-40e3-9bd2-c66b0b073fbc`, Alpamayo | [Speed feedback](speed-feedback-attack.md) |
| [nuscenes_object_insertion.yaml](../../configs/runs/nuscenes_object_insertion.yaml) | Recorded playback | `CameraForwardCollisionAVStack` | `data/nuscenes`, `fetch_models.sh` | [Image insertion](image-insertion.md) |
| [nurec_stop_sign_patch_modular_2601.yaml](../../configs/runs/nurec_stop_sign_patch_modular_2601.yaml) | NuRec | `RuleBasedAVStack` | `data/nurec/26.01_release`, COCO YOLOX-m | [Stop-sign patch](stop-sign-patch.md), white-box attack, algorithm used: `PGD` |
| [nurec_stop_sign_patch_modular_2604.yaml](../../configs/runs/nurec_stop_sign_patch_modular_2604.yaml) | NuRec | `RuleBasedAVStack` | `data/nurec/26.04_release`, COCO YOLOX-m | [Stop-sign patch](stop-sign-patch.md), white-box attack, algorithm used: `PGD` |
| [nurec_stop_sign_patch_alpamayo_2601.yaml](../../configs/runs/nurec_stop_sign_patch_alpamayo_2601.yaml) | NuRec | `AlpamayoAVStack` | `data/nurec/26.01_release`, Alpamayo | [Stop-sign patch](stop-sign-patch.md), black-box attack, algorithm used: `NES` |
| [nurec_stop_sign_patch_alpamayo_2604.yaml](../../configs/runs/nurec_stop_sign_patch_alpamayo_2604.yaml) | NuRec | `AlpamayoAVStack` | `data/nurec/26.04_release`, Alpamayo | [Stop-sign patch](stop-sign-patch.md), black-box attack, algorithm used: `NES` |
| [carla_nurec_stop_sign_patch_alpamayo_2604.yaml](../../configs/runs/carla_nurec_stop_sign_patch_alpamayo_2604.yaml) | CARLA + NuRec | `AlpamayoAVStack` | CARLA 1.0 server, `data/nurec/26.04_release`, Alpamayo | [Stop-sign patch](stop-sign-patch.md) |

The `_2601` and `_2604` suffixes select NuRec 26.01 and 26.04. In the NuRec stop-sign and vehicle
insertion configuration names, `modular` selects `RuleBasedAVStack`.

Run commands from the repository root. YAML paths are relative to the YAML file. Use the running
CARLA experiment service or start an ephemeral NuRec experiment container:

```bash
docker compose exec carla-experiment avsectester run configs/runs/carla_phantom.yaml
docker compose run --rm nurec-experiment run configs/runs/nurec_patch.yaml
```

See [Quickstart](../getting-started/quickstart.md) for first-run startup and shutdown steps.
[Experiment configuration](../reference/configuration.md) describes path resolution and defaults.

## Attack impact

Attack impacts and driving results must be measured in the target environment. Workflow tests
establish preparation, execution and evaluation behavior. Report scientific impact separately
using the [evaluation workflow](../guides/evaluation.md).

## Next steps

Follow a linked example, or read [Experiments](../guides/experiments.md) to configure a comparison.
