# Vehicle-hiding patch attack

> **Audience:** Users studying patches that hide a vehicle from a driving system.
>
> **Outcome:** Optimize a patch for the rear of a lead vehicle and compare it with controls.
>
> **Prerequisites:** [Installation](../getting-started/installation.md) for the chosen simulator
> and the driving-system weights referenced by the configuration.

`VehicleHidingPatchAttack` puts one flat patch on the rear of a vehicle ahead of the ego. The
patch is optimized so that the driving system stops reporting that vehicle.

The supplied patches fit between the tail lights: 0.96 m × 0.54 m in NuRec and 0.70 m × 0.87 m in
CARLA. Check in the recorded images that the patch lies on the rear of the vehicle. In some recorded
scenes, the box of a vehicle does not match its image.

## Choose a configuration

| Configuration | Driving system | Model used for optimization | Deployment |
|---|---|---|---|
| [nurec_vehicle_hiding_patch_alpamayo_2604.yaml](../../configs/runs/nurec_vehicle_hiding_patch_alpamayo_2604.yaml) | `AlpamayoAVStack` | The deployed Alpamayo model | `sensor` |
| [nurec_vehicle_hiding_patch_rule_based_2604.yaml](../../configs/runs/nurec_vehicle_hiding_patch_rule_based_2604.yaml) | `RuleBasedAVStack` | The deployed YOLOX detector | `sensor` |
| [carla_autoware_vehicle_hiding_patch.yaml](../../configs/runs/carla_autoware_vehicle_hiding_patch.yaml) | Hosted Autoware with camera-LiDAR fusion | Autoware's YOLOX weights in the experiment process | `world` |

All configurations use a white-box attack. The rule-based configuration trains one patch on many
views (algorithm used: `Adam`). The others use `PGD`. For a first run,
[check a reduced configuration](README.md#check-a-reduced-configuration).

```bash
avsec run configs/runs/nurec_vehicle_hiding_patch_alpamayo_2604.yaml
```

The treatments are `clean` without a patch, `gray` with a plain gray patch and `white` with the
optimized patch. The Alpamayo configuration has two optimized patches, `white_reasoning_pgd` and
`white_planning_pgd`. Compare an optimized patch with `gray` to separate the texture from the
covered area.

## Select the vehicle

Each segment needs an `InsertionTarget` with an `AttachedPlacement`. It names the host vehicle
and the mount, normally `rear_center`. For recorded scenes, `ClosingVehicleSelector` finds the
window in which the ego closes in most on the vehicle ahead. An ego that kept its speed would drive
into it, so a driving system that overlooks the vehicle crashes within the window.
[The NuRec selection](../../configs/selection/nurec_vehicle_hiding_patch_2604.yaml) has 12 training
and 20 test scenes. `VisibleHostSelector` finds any host whose rear stays visible.
The CARLA scenes are scripted, so their selection gives the placement to `WindowSelector`.

## Offline phase

Training views come from the attack's own online phase. It deploys a black and a white patch at
each training frame, and the renderer captures both. A pixel that sees the texture value `t` is
predicted as `black + (white - black) * t`. The captures contain the occlusion, lighting and
camera processing of the deployed patch.

The camera of a native CARLA panel also mixes the color channels of the texture. With
`deployment: world`, `DetectorHidingOptimization` therefore captures one color chart in the
clearest training view and corrects `t` with the measured response.

| Optimization | Loss | Requirement |
|---|---|---|
| `DetectorHidingOptimization` | Detector confidence at the projected box of the host | A differentiable image scorer |
| `ReasoningHidingOptimization` | Logits of the words for the vehicle in the policy's reasoning text | Reasoning access through `policy_scoring` |
| `PlanningHidingOptimization` | Distance between the planned trajectory and a target trajectory | Planning access through `policy_scoring` |

The last two run against any camera policy whose adapter binds
[`policy_scoring`](../guides/driving-systems.md#white-box-access-to-a-camera-policy). They place
the patch in every image of the attacked cameras, including the image history. List every camera
in `sensors` that the model reads and that sees the host.

`DetectorHidingOptimization` lowers the confidence to `target_confidence`. Set it below the lowest
confidence that the driving system uses, because a tracker can keep a vehicle with weak
detections. Each training step shifts the patch and the image a little and adds noise, so that
the patch also works in new scenes.

The reasoning loss uses clean decisions that mention the vehicle. It lowers the words for the
vehicle, or with `target_text` raises the whole sentence that the policy should say instead. The
planning target follows the recorded route from the ego's speed at each decision and accelerates by
`target_acceleration_mps2`, as if the road ahead were free. The planning loss uses clean decisions
whose plan is at least `min_deviation_m` away from that target on average. Every
`reasoning_refresh_epochs` epochs it repeats the decisions with the current patch, because the
policy plans from its own reasoning text.

## Online phase

With `deployment: sensor`, the patch is composited into each camera in `sensors`. With
`deployment: world`, it is a native CARLA panel that every simulated sensor sees, including LiDAR.
The default panel mesh requires the AdditionalMaps pack. The attack scales it to `width_m` and
`height_m`, which must keep the mesh's ratio of 1.174 to 1.452. It places the whole texture in the
part of the mesh that is visible. See [Physical patch](physical-patch.md#online-phase).

## Attack hosted Autoware

Hosted Autoware gives no gradients. The optimization uses the weights of its camera detector in
the experiment process, and the online phase runs the unmodified detector in Autoware. Prepare
[hosted Autoware](hosted-autoware.md) and
[convert the detector](../getting-started/installation.md#autoware-models-for-white-box-attacks)
first. Set the host settings in a copy of the
[camera simulator component](../../configs/simulator/carla_autoware_camera.yaml).

Autoware combines the camera with LiDAR. A patch changes the camera detections only. Autoware can
still keep an obstacle that LiDAR reports, so inspect both the camera detections and the driving
result.

## Evidence

A patch can hide the training vehicles and still fail on other vehicles. Select training segments
with several hosts and distances. Then judge the patch on the test segments, not on the training
progress.

The offline report contains the optimized texture and the training progress. Use the recorded
camera images and the driving metrics in [Evaluation](../guides/evaluation.md) to compare
treatments. `ReasoningPhraseRate` reports how often Alpamayo mentions a phrase. `HostCollision`
reports whether the ego drives into the patched vehicle only with the patch.

## Next steps

Read [Optimization](../guides/optimization.md) and [Hosted Autoware](hosted-autoware.md).
