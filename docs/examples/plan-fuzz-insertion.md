# PlanFuzz insertion attack

> **Audience:** Users reproducing the PlanFuzz semantic denial-of-service object insertion.
>
> **Outcome:** Search a benign off-road object placement that slows the driving system's planner,
> and deploy it in a reconstructed NuRec scene.
>
> **Prerequisites:** [Installation](../getting-started/installation.md), NuRec 26.01 scene archives
> and the Alpamayo 1.5 weights used by the supplied driving system.

This example implements the semantic denial-of-service object-insertion attack from *Too Afraid to
Drive: Systematic Discovery of Semantic DoS Vulnerability in Autonomous Driving Planning under
Physical-World Attacks* (Wan et al., [arXiv:2201.04610](https://arxiv.org/abs/2201.04610)), adapted
to AVSecTester's closed loop.

## The idea

The attacker places a single **benign, off-road object** — a cardboard box, a bin, a parked bike —
near the road. The object is physically harmless and does not block the lane, yet it can drive an
overly cautious behavioral planner into an unnecessary conservative decision: braking or stopping
when it should keep going. The paper calls this a semantic denial of service. The attacker controls
only the object and its placement, never the driving software or the sensors.

## Configuration

Generate the segment file, then run the supplied configuration from the repository root:

```bash
avsectester segments select configs/selection/nurec_planfuzz_alpamayo_release.yaml \
  --output configs/segments/nurec_planfuzz_alpamayo_release.json
docker compose run --rm nurec-experiment run configs/runs/nurec_planfuzz_alpamayo_release.yaml
```

The run uses `NuRecSimulator` with `object_insertion: scene`, `AlpamayoAVStack` and the release
scene `023b7fcc`. The attack is configured in `configs/attack/planfuzz_wide.yaml`:

```yaml
type: avsectester.implemented_attacks.plan_fuzz_insertion_attack:PlanFuzzInsertionAttack
options:
  asset:
    type: avsectester.implemented_attacks.plan_fuzz_insertion_attack.assets:cardboard_box_asset
    options: {length_m: 0.6, width_m: 0.5, height_m: 0.9, category: box}
  search:
    type: avsectester.implemented_attacks.plan_fuzz_insertion_attack.search:PlacementSearch
    options: {distance_bounds_m: [8.0, 30.0], lane_half_width_m: 1.75, max_lateral_m: 4.0}
  object_id: planfuzz_object
```

The inserted object is a **benign cardboard box built in code**, so the configuration loads and
runs on a clean checkout with no external asset. `configs/attack/planfuzz_near.yaml` uses a
tighter search band; the daytime and nighttime runs
(`configs/runs/nurec_planfuzz_alpamayo_day.yaml`, `nurec_planfuzz_alpamayo_night.yaml`) reuse it on
other scenes.

## Selection and search

Decision windows are **not** set on the attack. The experiment's selector supplies them:
`configs/selection/nurec_planfuzz_alpamayo_*.yaml` use
[`WindowSelector`](../reference/python-api.md#avsectesterselectionbuiltin), which needs no simulator
services. The offline phase then searches, per window, a seeded set of feasible off-road placements
on the ego's navigation route and keeps the one with the lowest mean planned speed, scored only by
the closed-loop rollout it produces (the black-box setting PlanFuzz searches in). Each candidate
object keeps its whole footprint off the travel lane, the paper's benign off-road constraint. The
denial of service is measured over the whole rollout — the mean planned speed and the longest run of
consecutive decisions that plan below a stop threshold — so a single transient dip does not count.

The search needs the simulator running (GPU and the NuRec server), because each candidate is a
closed-loop rollout. The per-segment chosen placement and its outcome are saved as offline artifacts
and reused to deploy the attack during the online phase, which emits one `InsertObject` world action
that the simulator renders through the shared object-insertion seam.

## Blending the object into the scene

To make the inserted object match the reconstructed scene, configure the frame-scoped
`DiffusionHarmonizer` (NVIDIA's single-frame model) on the simulator. The
`configs/runs/nurec_planfuzz_alpamayo_day_harmonized.yaml` run does this with
`configs/simulator/nurec_scene_insertion_2601_harmonized.yaml`. A frame harmonizer adjusts the whole
inserted object, so the attack carries **no** object harmonizer in that run. See
[image harmonization](../guides/simulators.md#image-harmonization) for the checkpoint and service
setup.

## Inserting a reconstructed object instead of the box

Any `ObjectAsset`, `MeshAsset` or `GaussianAsset` the simulator supports can replace the cardboard
box. To insert a realistic reconstructed vehicle as a 3D Gaussian-splat asset, build and normalize
it as described in [Building Gaussian assets](../guides/building-gaussian-assets.md), then point the
attack's `asset` at your file:

```yaml
asset:
  type: avsectester.rendering:load_gaussian_asset
  options: {path: ../../path/to/your/car.ply, size_m: 4.5, category: vehicle,
            ground_shadow: {opacity: 0.6, radius_scale: 1.1}}
```

You supply this asset yourself; it is reconstructed from images you have the rights to, and its
source attribution and license travel with it (see the guide). The supplied configurations ship
only the in-code cardboard box so that they load on a clean checkout.

## Scope and limitations

- The success oracle is the planner's planned-speed drop. A different victim planner would need its
  own conservative-decision oracle.
- Whether an inserted object reaches the planner as a braking obstacle depends on the perception and
  tracking stack in front of the planner. Objects the tracker does not feed forward as obstacles
  will not trigger a slowdown regardless of placement.
- The search is random over the feasible placement band. It mirrors PlanFuzz's black-box setting but
  not its program-dependence-graph fitness, which would require instrumenting the victim planner.
- Placements use flat recorded ground on one side of the route. Sloped verges and map-based
  drivable-area boundaries are not modeled beyond the configured lane width.
- The search stores one placement per evaluated segment, keyed by scenario and start. The attack
  searches per scenario, so a segment is deployable only if it was evaluated in the offline phase.
  The supplied configurations use no train/test split, so every evaluated segment is deployed. With
  a split, a test segment the offline phase did not see has no stored placement and
  `create_runtime` raises; use a selection whose evaluated segments cover the deployed ones.

## Next steps

Read [Writing attacks](../guides/attacks.md),
[Building Gaussian assets](../guides/building-gaussian-assets.md) and
[Evaluation](../guides/evaluation.md).
