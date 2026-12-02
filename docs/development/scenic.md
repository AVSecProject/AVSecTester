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
configs/scenario/<name>.scenic
        │  Scenic: scene geometry + attack-role labels + params
        ▼
scripts/scenario/materialize.py
        │  1. sample scene(s) → CARLA recipe(s)   (generative)
        │  2. clean rollout (no attack) → RECORD ego poses + camera frames + map
        │  3. select approach + bind labels → write metadata file (save_metadata)
        ▼
configs/dataset/<selected>.yaml   → a recorded-CARLA dataset (ego route, like NuRec)
configs/runs/<run>.yaml           → dataset + simulator + avstack + attack + metadata.load
```

Four pieces:

1. **`configs/scenario/<name>.scenic`** — Scenic describes the scene (ego on a lane approaching an
   intersection, a stop sign ahead within range) **and labels** that sign `patch_host`, with
   `param`s (approach range, hold steps). A small `avsectester.scenic` model library defines the
   attack-role classes/properties and param conventions. **Attacks never import Scenic.**

2. **`scripts/scenario/materialize.py`** — samples the Scenic program into CARLA recipe(s), runs a
   clean rollout to record them (see below), selects the approach, binds the labeled object to the
   generated sign, and writes an `avsectester.metadata` file via `save_metadata`.

3. **A route-carrying CARLA dataset (the gap to build) — metadata only.** `CarlaDataset` is
   *recipe-only*: `frame_data()` returns `Unavailable("recipe_only")`, so it has **no ego poses
   before execution**. Option B needs a CARLA dataset whose `frame_data.ego` carries the driven
   route, so `route_points` exist and the recorded-data path (including `select_stop_approach`)
   works. **We store only scenario meta — the recipe plus the clean-rollout ego/actor trajectory
   plus the map reference — and let CARLA re-render frames on demand.** No sensor data is stored:
   the white-box optimizer renders every training frame through `context.services`
   (`ClosedLoopSession` + `RenderRequest`), reading only `frame_data.ego` for poses, and CARLA is
   deterministic, so replaying the recipe with the recorded prescribed motion reproduces the scene
   exactly. This is lighter than NuRec, which must store clip data for its neural renderer, and it
   fits "AVSecTester is not a data repo". Concretely this extends `CarlaRecipe`/`CarlaDataset` with
   a recorded ego/actor trajectory (reusing `PrescribedMotion`) rather than adding an image store.

4. **Configs.** `configs/dataset/<selected>.yaml` points at the recorded-CARLA dataset (metadata
   and pointers, not raw data); `configs/runs/<run>.yaml` references it and sets
   `metadata.load: <scenic metadata file>`.

### Why run clean first (the route question)

`route_points` is the sequence of ego poses along the approach — the viewpoints the patch optimizer
renders from, not a selection artifact. A CARLA ego **drives closed-loop**, so its trajectory only
exists after a run. A **clean (no-attack) rollout** yields real ego poses, the real stop frame and
the real line-crossing distance — no synthetic data — and turns the generated scene into a
*recording*. Once it is a recording, the existing recorded-data pipeline consumes it unchanged, and
**CARLA matches NuRec, which already carries route data.** (A future variant lets the attacker
sample a plausible approach from the lane network instead — a more realistic offline threat model,
but an attack-side change kept out of this first integration.)

## Attacks stay Scenic-agnostic

The contract between a scenario and an attack is **role names + params in `user_data`**, not the
Scenic language. The `.scenic` file labels one object `patch_host`; `materialize.py` binds it to the
generated sign and writes `sign_id`/`sign_pose`/`sign_extent` into `user_data`. The attack declares
it needs a `patch_host` target, `validate_segment` checks the labels are present when fed actual
data, and `create_runtime`/`run_offline` consume them. Scenic is an optional dependency used only by
the materialize script.

## Phased plan

- **Phase 1 — no live CARLA needed (buildable and unit-testable now):** the recorded-CARLA dataset
  class + config schema, mirroring `NuRecDataset` (`frame_data.ego`, `recorded_ego`, `scenario_map`
  from the already-supported `read_opendrive`); the `avsectester.scenic` model library
  (`patch_host` role + param conventions); the `materialize.py` structure and label-binding logic
  that does not need a server. Tested with a small recorded fixture via the dataset's own
  round-trip — no fabricated sensor data.
- **Phase 2 — needs the CARLA server + GPU (pinned `carlasim/carla:1.0`, available on this host):**
  the recorder (clean rollout → on-disk recording), end-to-end `materialize.py` on a real town,
  `select_stop_approach` over the recorded CARLA scenario, the metadata file.
- **Phase 3:** run attacked treatments on the recorded-CARLA dataset and wire the scenario to a
  leaderboard game (game freezes on the `.scenic` spec + source; the metadata file is already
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
