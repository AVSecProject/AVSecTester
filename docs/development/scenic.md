# My Instruction

## Background

The overall framework is for testing and evaluating security designs. Taking an attack leaderboard as one example, we should publish a `game` which defines a set of scenarios and attack evaluation metrics, leaving users to implement one attack and evaluate on it.

## Overall Architecture

Stage 1: scenario selection. By having a DSL described scenario (i.e., in scenic language), we generate reproduciable simulation scenarios, specially some metadata. Such simulation data form a new dataset for evaluating certian group of attacks.

This is different on Carla and nurec. Carla: scenic API can directly produce different Carla setups and run them; record the generated scenario meta and run log as the reproduciable dataset. NuRec: the scenic definition work like a filter to choose scenes and frames from collected nurec data; record the indices of scenes and frame IDs as the reproducible dataset.

Stage 2: Attack. Including metadata generation, offline stage, and online stage. Unchanged from existing attack pipeline mostly.

The metabuilder gets the reproducibale dataset, go over it, and label necessary attack specific labels to certain scene elements, for the ease of later attack implementation. Offline and online stages use the attack meta for implementation.

## Detailed Components

configs/scenario/<name>.scenic: scene geometry definitions, including the objects in the scene, relative poses of them, the road devices, distance thresholds, etc. It is a lightweight definition not tangled with attack design.

carla_sample_scenes.py: take in a .scenic file as input, produces a set of carla simulation cases, run these cases in CARLA so we also have normal driving route recorded. Save the result in a metadata file.

nurec_filter_scenes.py: take in a .scenic file as input, parse collected nurec scene data to produce a set of nurec sequences whose initial state satisfies the description in .scenic, basically the nurec scene index plus starting and end frame ids locates one nurec sequence. Save the result in a metadata file.

data_loader.py: For executing attacks on the selected dataset, it needs to load the metadata file produced by carla_sample_scenes or nurec_filter_scenes, plus loading relavant Carla or NuRec info, produces a set of ScenarioView objects which is the packaged interfae of describing an attack scenario.

metabuilder.py in attacks: Takes ScenarioView objects in normally, label attack-specific labels if necessary. Itself does not do selection at all; only annotations. Downstream attacks follow unchanged.

---

# Implementation Plan

Status: **plan** — this records how the code will be aligned to the design above. No refactor yet.
Principle: reuse existing framework code (datasets, `ScenarioView`, `ClosedLoopServices`, the attack
pipeline); add the thin Scenic-driven selection layer; keep the attack almost unchanged.

## Data flow

```
configs/scenario/<name>.scenic
   │  Stage 1 — selection (reuses Scenic's parser; .scenic is attack-agnostic)
   ├─ CARLA:  carla_sample_scenes.py ─ Scenic produces + runs cases ─► metadata: {sim config + route}
   └─ NuRec:  nurec_filter_scenes.py ─ .scenic filters scenes/frames ─► metadata: {scene id + [start,end]}
   │
   │  data_loader.py  (reuses dataset ─► ScenarioView; selects by the metadata)
   ▼
   ScenarioView objects  (ego route + ScenarioMap; identical interface for CARLA and NuRec)
   │  Stage 2 — attack (existing pipeline, unchanged)
   ▼
   metabuilder (annotate only) ─► offline ─► online
```

## Metadata (minimal, reproducible — never full sensor data)

One JSON schema for both sources; each entry locates one scenario sequence:

- **CARLA**: the **simulation configuration** (the `CarlaRecipe`: map, ego spawn, actors, sensors)
  plus the **ego route** recorded from one normal run (list of poses + velocities, per decision).
  Rendering is re-done on demand from the config; the route is stored because `ScenarioView` needs
  it, NuRec has it, and some attacks use it (compatibility).
- **NuRec**: the **scene index** (clipgt scene id) plus the **start/end frame ids** of the sequence.

(Implemented via the existing versioned `avsectester.metadata` file where possible; it already holds
`(scenario_id, start, stop)` per entry — we extend it to carry the CARLA config + route.)

## Components — build / change / reuse

| Component | Action | Reuse |
|---|---|---|
| `configs/scenario/<name>.scenic` | keep; lightweight geometry + distance thresholds; no attack params | current `stop_sign_approach.scenic` |
| `scripts/scenario/carla_sample_scenes.py` | **new** (replaces `sample_scene.py`+`materialize.py`): `.scenic` → Scenic produces CARLA cases, run one normal pass, record `{config + route}` | Scenic CARLA API; `CarlaRecipe`/`CarlaDataset` for the config; existing run to record the route |
| `scripts/scenario/nurec_filter_scenes.py` | **rename/refocus** `filter_nurec.py`: `.scenic` → filter NuRec scenes/frames → `{scene id + [start,end]}` | `NuRecDataset`, `ScenarioMap`, Scenic parser for the filter predicate |
| `scripts/scenario/data_loader.py` | **new, thin**: read a Stage-1 metadata file + the source dataset, yield `ScenarioView`s **restricted to the selected scenarios/frames** | `ClosedLoopServices.scenario(...)`; add a "select by metadata" option rather than iterating all `dataset.scenarios()` |
| `metabuilder.py` (attack) | **annotate only**: `build_metadata(view)` labels the attack's inputs on a given (already-selected) `ScenarioView`; lightweight, no selection, no rejection gates | fold the labeling (sign pose/extent, route points) back here; delete `avsectester/scenario/{stop_sign_approach,spec}.py` |
| attack offline/online | unchanged | existing |

## Loading — reuse, don't replace

The framework already turns a dataset into `ScenarioView`s via `ClosedLoopServices.scenario(id, seed)`.
`data_loader` only adds selection: read the metadata, build the matching `CarlaDataset`/`NuRecDataset`
(for CARLA, seed it with the stored config + route so `frame_data` uses the recorded route instead of
re-simulating; rendering still re-runs the sim on demand), and yield `ScenarioView`s for exactly the
selected scenes/frame windows. No new scene abstraction.

## Environments

Scenic stays isolated in `avsec-scenic` (a `trimesh<5` conflict). The Stage-1 scripts
(`carla_sample_scenes`, `nurec_filter_scenes`) run there (they parse/run Scenic) and write the
metadata JSON; `data_loader` and the attack pipeline run in the project env and read it. The JSON is
the cross-env boundary, as today.

## Migration from the current branch

1. Restore `metabuilder.build_metadata` as the lightweight **annotator**; delete
   `avsectester/scenario/stop_sign_approach.py` and `avsectester/scenario/spec.py` (misplaced).
2. `filter_nurec.py` → `nurec_filter_scenes.py`: emit scene/frame-index metadata (selection only).
3. `sample_scene.py` + `materialize.py` → `carla_sample_scenes.py`: record `{config + route}`.
4. Add `data_loader.py` and the "select by metadata" option on the loading path.
5. Point the stop-sign run configs at the Stage-1 metadata via the loader.

## Open items

- CARLA normal-run route: produced by a single clean pass (Scenic's CARLA behaviors, or the
  AVSecTester AV); only poses+velocities are kept.
- Whether the CARLA Stage-1 script needs the `carla` client in `avsec-scenic`, or runs the normal
  pass through the existing AVSecTester CARLA runtime and only uses Scenic for scene generation.
- First scenario: the white-box stop-sign patch; `.scenic` selects a stop-sign approach.
