# Scenic-driven attack scenarios

Status: design. First example: the stop-sign patch on CARLA (generative).

## Goal

Describe an attack scenario in [Scenic](https://scenic-lang.org/) — what road, what objects, what
geometric relations — and **label attack roles on the same scene** (for example, mark one object as
the patch host). From that one description, produce the dataset and the attack metadata that
AVSecTester runs on, either by generating scenes in CARLA or by filtering recorded scenes (NuRec).

## How selection and labels work today

Attack metadata is a sequence of `AttackSegment(scenario_id, start, stop, user_data)`:

- `scenario_id` + `start`/`stop` select **which data and which frame interval**.
- `user_data` carries the **attack labels on the scene**. For the stop-sign patch that is the
  target object and its geometry: `sign_id`, `sign_pose`, `sign_extent`, `sign_native_category`,
  plus `stop_line_*`, `route_points`, `recorded_stop_frame`, `line_route_distance_m`.

`Attack.build_metadata(scenario: ScenarioView)` computes those segments. For the stop sign it runs
`select_stop_approach` (a geometric filter) at prepare time and packs the result into `user_data`.
The segments are then consumed downstream:

- `run_offline` optimizes the patch by **rendering the sign from the ego's approach viewpoints**
  (`route_points`, binned by route-distance to the stop line); the rollout optimizer starts from
  `route_points[start]`.
- `create_runtime` → `replica_placement` reads `sign_pose`/`sign_extent` to place the replica.
- `validate_segment` checks the labels are present and consistent.

**The metadata is not only selection — the attack runs on the labels it carries.** So Scenic does
not remove the segment concept; it changes where segments come from.

### The seam that already exists

`avsectester/experiment/metadata_file.py` + `engine.py` support `metadata.load` / `metadata.save`:
a versioned, SHA256-tracked JSON file (`format: "avsectester.metadata", version: 1`,
`dataset_type`, `segments[...]`). When `metadata.load` is set, the engine loads segments from the
file **instead of calling `build_metadata`**. The base `Attack.build_metadata` even defaults to
raising "set `metadata.load`". Scenic plugs into this existing interface — it produces the file.

## Architecture (option B)

```
configs/scenario/<name>.scenic        Scenic: scenario SELECTION — which attack, which
        │                             target object (by OpenDRIVE signal id), scene params
        │  Step A — scripts/scenario/sample_scene.py   (env: avsec-scenic)
        ▼
<scene>.json                          sampled params + target_signal_id + ego pose
        │  Step B — scripts/scenario/materialize.py    (general scene→recipe compiler)
        ▼
configs/dataset/<selected>.yaml   → CarlaDataset: ego approach-and-stop route (like NuRec)
configs/runs/<run>.yaml           → dataset + simulator + avstack + attack
```

The split is deliberate: **Scenic owns scenario selection; the scripts are general drivers;
scenario specifics live in the `.scenic` config, never in the scripts.**

1. **`configs/scenario/<name>.scenic` — Scenic selects the scenario.** It reads the map's
   OpenDRIVE signals and picks a stop sign (`signal.type == "206"`), emitting its `openDriveID`
   as `param target_signal_id`, plus `param attack`, `param approach_behavior` and the scene
   params (`approach_m`, `cruise_mps`, `hold_steps`). **Scenic does handle stop signs** — its
   driving domain parses OpenDRIVE `Signal`s (type 206 = stop sign) and exposes `openDriveID`,
   which equals the CARLA landmark id and the `read_opendrive` control id. (It does *not* expose
   a signal's position or controlled lane — signal parsing is "a work in progress" — so the
   approach geometry is resolved in Step B, not here.) **Attacks never import Scenic.**

2. **`scripts/scenario/sample_scene.py` (Step A) and `materialize.py` (Step B) are general.**
   `sample_scene` compiles and samples any `.scenic`, writing the params + ego pose to JSON.
   `materialize` is a scenario-agnostic compiler: it reads `target_signal_id` and the params,
   finds that landmark **by id** (no hardcoded sign type), places the ego on the controlled
   approach lane, and authors the ego route named by `approach_behavior` (`approach_and_stop`
   follows the lane centerline, cruises, and brakes to rest just short of the stop line). It
   emits a `CarlaDataset` recipe whose `motion.ego` is that route.

3. **The ego route must be *prescribed* — `generate_frame_data` does not drive the AV stack.**
   `CarlaDataset.frame_data()` returns `Unavailable("recipe_only")`, so `ScopedServices.frame_data`
   generates it via `simulator_runtime.generate_frame_data(...)` — which **replays the recipe's
   prescribed `motion.ego`**; it takes no AV stack. So the "recorded route" the attack selects on
   is the authored approach-and-stop trajectory (one `ActorState` per decision, framework-world),
   the CARLA analogue of NuRec's recorded route. (An earlier draft wrongly assumed `frame_data`
   drives the AV stack clean and yields the route "for free"; it does not.)

   **Selection runs on the CARLA scenario directly — no `metadata.load` needed.** The exported
   `Town10HD_Opt.xodr` gives its stop signs (946/947/948) with `pose_reference="face_center"` and
   real extent, so `read_opendrive` satisfies the attack's sign geometry and
   `select_stop_approach` finds the approach on the prescribed route (validated: segment selected).
   The attack's `build_metadata` is used as-is; no metadata file and no actor-geometry binding.
   (If a future town exports degraded signs, fall back to reading the placed CARLA actor.)

4. **Configs.** `configs/dataset/<selected>.yaml` points at the recorded-CARLA dataset (metadata
   and pointers, not raw data); `configs/runs/<run>.yaml` references it and sets
   `metadata.load: <scenic metadata file>`.

### Why the route is not a problem (the question that started this)

`route_points` is the sequence of ego poses along the approach — the viewpoints the patch optimizer
renders from, not a selection artifact. A CARLA ego's trajectory exists only after a run, but
`ScopedServices.frame_data` already **generates and caches a clean rollout on demand**, so the route
is produced by real simulation, never fabricated, and `materialize.py` takes `route_points` from the
prescribed approach trajectory it builds for the recipe (real lane geometry + a stopping profile),
which is what CARLA replays. (A future variant lets the attacker sample a plausible approach from
the lane network instead — a more realistic offline threat model, but an attack-side change kept out
of this first integration.)

## Attacks stay Scenic-agnostic

The contract between a scenario and an attack is **role names + params in `user_data`**, not the
Scenic language. The `.scenic` file labels one object `patch_host`; `materialize.py` binds it to the
generated sign and writes `sign_id`/`sign_pose`/`sign_extent` into `user_data`. The attack declares
it needs a `patch_host` target, `validate_segment` checks the labels are present when fed actual
data, and `create_runtime`/`run_offline` consume them. Scenic is an optional dependency used only by
the materialize script.

## Phased plan

- **Phase 1 — no live CARLA needed (buildable and unit-testable now):** the `avsectester.scenic`
  model library (`patch_host` role + param conventions); a `stop_sign_approach.scenic` authoring
  file; the pure builder that turns explicit sign geometry + ego approach + stop line into an
  `AttackSegment` and round-trips it through `save_metadata`/`load_metadata` and `validate_segment`.
- **Phase 2 — needs the CARLA server + GPU (pinned `carlasim/carla:1.0`, available on this host):**
  `materialize.py` builds a `CarlaRecipe` placing the ego on a stop-sign approach lane in
  `Town10HD_Opt` (geometry from `read_opendrive`), plus the dataset/run configs. A short clean
  rollout confirms the ego drives the approach and `select_stop_approach` finds it on CARLA. (Done:
  the town map is exported to `data/carla_maps/Town10HD_Opt.xodr` and its stop signs read cleanly.)
- **Phase 3:** run attacked treatments (`metadata.load` + the stop-sign patch) and wire the scenario
  to a leaderboard game (game freezes on the `.scenic` spec + source; the metadata file is already
  SHA256-tracked for provenance).

## Open items

- Recording format: store only scenario meta (recipe + recorded ego/actor trajectory + map ref)
  and re-render in CARLA on demand. No raw sensor data is stored; the simulator reconstructs the
  scene deterministically.
- Map: CARLA OpenDRIVE is already read by `read_opendrive` (used by `CarlaDataset.scenario_map`);
  reuse it for the route-carrying CARLA dataset.
- NuRec generative-vs-query path (Scenic as a filter over recordings) is deferred; this note covers
  the CARLA generative path only.
- Determinism: Scenic sample seed ↔ run seed; recording and selection provenance (the metadata file
  already carries a SHA256).

## Testing constraint

The recorder and the end-to-end run need the CARLA server and a GPU. Per the project rules these are
not started without asking, and results are never fabricated. Phase 1 is buildable and unit-testable
without a server.
