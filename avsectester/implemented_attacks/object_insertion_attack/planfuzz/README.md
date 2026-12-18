# PlanFuzz insertion attack

An implementation of the semantic denial-of-service object-insertion attack from *Too Afraid to
Drive: Systematic Discovery of Semantic DoS Vulnerability in Autonomous Driving Planning under
Physical-World Attacks* (Wan et al., arXiv 2201.04610), adapted to AVSecTester's closed-loop
driving stack and nuScenes NuRec scenes.

## The idea

The attacker places a single **benign, off-road object** — a cardboard box, a bin, a parked bike —
near the road. The object is physically harmless and does not block the lane, yet it drives an
overly cautious behavioral planner into an unnecessary conservative decision: braking or stopping
when it should keep going. The paper calls this a semantic denial of service. The attacker controls
only the object and its placement, never the driving software or the sensors.

## How this implementation expresses it

AVSecTester's modular planner, `RuleBasedPlanner`, slows for a tracked obstacle that falls inside
its lead-vehicle corridor (`ego_half_width_m + lateral_margin_m`) within `vehicle_lookahead_m`
ahead. That corridor is wider than the travel lane, which is exactly the kind of over-wide buffer
PlanFuzz exploits: an object placed **off the lane but inside the corridor** induces braking.

- **Victim and oracle.** The denial of service is measured on the whole rollout, not one decision:
  the mean planned speed (the search objective) and the longest run of consecutive decisions that
  plan below a stop threshold. It counts as triggered when the object adds a sustained run of
  stop-planning decisions beyond the clean rollout and lowers the mean planned speed. A single
  decision dipping to a near-stop as the tracker first locks the object is not a denial of service.
  See [objective.py](objective.py).
- **Physical-realizability constraint.** The object must keep its whole footprint off the travel
  lane (`object_clears_lane`), the benign off-road condition from the paper. See
  [placement.py](placement.py).
- **Search.** The placement is searched black-box: each candidate `(distance, lateral offset)` on
  the ego route is scored only by the closed-loop rollout it produces, and the strongest feasible
  slowdown is kept. There is no gradient and the object itself is not optimized. See
  [search.py](search.py).
- **Insertion.** The attack reuses the framework's object-insertion seam unchanged. The online
  phase emits one `InsertObject` world action, which the simulator renders through its
  `insert_object` method — the NuRec simulator for nuScenes 3DGS scenes. The same seam carries the
  built-in sign, vehicle and other insertion attacks, so no new insertion API is introduced. See
  [online.py](online.py) and the shared action in
  [../../../attack/insertion/action.py](../../../attack/insertion/action.py).

## Configuring the attack

The attack takes a benign asset (a cardboard box by default), a placement-search configuration, an
optional harmonizer and the inserted object's id. Any `ObjectAsset`, `MeshAsset` or `GaussianAsset`
the simulator supports may be inserted. The decision windows are **not** set on the attack: they
come from the experiment's segment selector (for example
`avsectester.selection.builtin:WindowSelector`), and the search runs over those windows.

```python
from avsectester.implemented_attacks.object_insertion_attack import PlanFuzzInsertionAttack
from avsectester.implemented_attacks.object_insertion_attack.planfuzz import (
    PlacementSearch, cardboard_box_asset,
)

attack = PlanFuzzInsertionAttack(
    asset=cardboard_box_asset(length_m=0.6, width_m=0.4, height_m=0.5),
    search=PlacementSearch(
        distance_bounds_m=(8.0, 30.0),
        lane_half_width_m=1.75,
        clearance_m=0.1,
        max_lateral_m=4.0,
        iterations=24,
        seed=0,
        stop_speed_mps=0.5,
        min_slowdown_mps=0.5,
    ),
    object_id="planfuzz_object",
)
```

A ready-to-run example set lives under `configs/`: the `attack/planfuzz_gaussian_*.yaml` components,
the `selection/nurec_planfuzz_alpamayo_*.yaml` window selectors, and the
`runs/nurec_planfuzz_gaussian_alpamayo_*.yaml` run configs for the daytime, dusk and night NuRec
scenes on Alpamayo 1.5. Generate the segment file with `avsectester segments select` before running.

The search runs in the offline phase and needs a simulator that exposes a `route_generator`
setting and renders inserted objects, such as the NuRec simulator. Each selected decision window is
rolled out once per candidate placement plus one clean baseline, so a full search needs the
simulator running (GPU and NuRec server for nuScenes/Alpamayo scenes). The per-segment chosen
placement and its outcome are saved as offline artifacts and reused to deploy the attack.

To blend the inserted Gaussian/mesh object into the scene, configure the frame-scoped
`DiffusionHarmonizer` (NVIDIA's single-frame model) on the simulator. See the
`configs/simulator/nurec_scene_insertion_2601_harmonized.yaml` example and its
`configs/runs/nurec_planfuzz_gaussian_alpamayo_day_harmonized.yaml` run, plus
[image harmonization](../../../../docs/guides/simulators.md#image-harmonization) for the checkpoint
and service setup.

## Scope and limitations

- The success oracle is the planner's planned-speed drop, which fits `RuleBasedPlanner`. A different
  victim planner would need its own conservative-decision oracle.
- Whether an inserted object reaches the planner as a braking obstacle depends on the perception and
  tracking stack in front of the planner. Objects the tracker does not feed forward as obstacles
  will not trigger a slowdown regardless of placement.
- The search is random over the feasible placement band. It mirrors PlanFuzz's black-box setting but
  not its program-dependence-graph vulnerability-distance fitness, which would require instrumenting
  the victim planner's source.
- Placements use flat recorded ground on one side of the route. Sloped verges and map-based
  drivable-area boundaries are not modeled beyond the configured lane width.
