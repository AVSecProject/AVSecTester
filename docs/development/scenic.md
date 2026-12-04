# Scenic-driven attack scenarios

AVSecTester tests and evaluates security designs on driving systems. A concrete use is an attack
**leaderboard**: we publish a *game* — a fixed set of scenarios plus attack-evaluation metrics — and
users implement one attack and evaluate it against the game. For that, scenarios must be
**reproducible** and defined independently of any particular attack. A
[Scenic](https://scenic-lang.org/) scenario is that definition: one attack-agnostic description of
scene geometry, used to build or select the scenarios an attack is then run on.

## Architecture

The pipeline has two stages. The `.scenic` scenario drives Stage 1 only; Stage 2 is the existing
attack pipeline, unchanged.

```
configs/scenario/<name>.scenic              attack-agnostic scene geometry
   │  Stage 1 — scenario selection (reuses Scenic's parser / API)
   ├─ CARLA (generate):  sample_scene.py → materialize.py ──► a CarlaDataset recipe
   │                                       {sim configuration + normal-run ego route}
   └─ NuRec (filter):    nurec_filter_scenes.py ───────────► a selection file
   │                                       {scene id + [start, stop] frames}
   │  Loading: ClosedLoopServices.scenario → ScenarioView, restricted to the selection
   ▼
   ScenarioView objects   (ego route + ScenarioMap; one interface for CARLA and NuRec)
   │  Stage 2 — attack (unchanged)
   ▼
   metabuilder (annotate only) ──► offline ──► online
```

**Stage 1 — scenario selection.** The `.scenic` yields reproducible scenarios, captured as minimal
metadata (never sensor data). CARLA *generates*: Scenic samples scene configurations, which are
compiled into a CARLA dataset recipe carrying the scene configuration and a normal-run ego route.
NuRec *filters*: the scenario acts as a selector over collected recordings, recording the scene
index and frame window of each sequence that satisfies it.

**Stage 2 — attack.** A scenario is loaded into `ScenarioView` objects; the attack's `metabuilder`
annotates attack-specific labels onto scene elements; the offline and online stages consume them.

## Components

- **`configs/scenario/<name>.scenic`** — scene geometry only: objects, relative poses, road devices,
  distance thresholds. Attack-agnostic. The bundled `stop_sign_approach.scenic` describes an ego
  approaching a stop-sign-controlled intersection.
- **`scripts/scenario/sample_scene.py`** (CARLA, Scenic env) — compiles a `.scenic` against a CARLA
  OpenDRIVE map and samples scene configurations (params + ego start) to JSON.
- **`scripts/scenario/materialize.py`** (CARLA, project env) — compiles a sampled scene into a
  `CarlaDataset` recipe: the simulation configuration plus the normal-run approach route the recipe
  replays. The recipe is the reproducible CARLA scenario.
- **`scripts/scenario/nurec_filter_scenes.py`** (NuRec, project env) — scans a NuRec corpus and keeps
  the sequences whose ego route satisfies the scenario (a lightweight geometric match, no attack
  labels, no success gates), writing the matches as a selection file.
- **`avsectester/experiment/selection.py`** — the `avsectester.selection` file: one scene index plus
  frame window per entry. Read/written by the Stage-1 scripts, the loader, and the engine.
- **`scripts/scenario/data_loader.py`** — `load_selected` yields the selected `ScenarioView`s (plus
  frame window) for a selection file, reusing `ClosedLoopServices.scenario`.
- **`metabuilder.py`** (in the attack) — takes a selected `ScenarioView` and labels attack-specific
  annotations on scene elements. It does **no selection** — only annotation — and is lightweight and
  permissive (no stop/facing/history gates): whether an attack succeeds on a scene is an evaluation
  question, not a selection one.

## Reproducible-scenario metadata (minimal — never full sensor data)

- **CARLA**: the `CarlaDataset` recipe — simulation configuration (map, ego spawn, actors, sensors)
  plus the normal-run ego route (per-decision poses + velocities). The route is kept because
  `ScenarioView` needs it, NuRec provides it, and some attacks use it, so the two sources stay
  compatible. Rendering re-runs CARLA on demand from the configuration.
- **NuRec**: the `avsectester.selection` file — the clipgt scene id and `[start, stop]` frame ids of
  each selected sequence. No labels; no sensor data.

## Loading and selection — reuse, do not replace

The framework already turns a dataset into `ScenarioView`s via `ClosedLoopServices.scenario(id,
seed)`. Selection only restricts *which* scenarios it is called on, through one of two entry points
that share the `avsectester.selection` file:

- **In a run config:** `metadata.select: <file>` makes the engine run the attack's `build_metadata`
  (annotation) over exactly the scenarios the file names — not every `dataset.scenarios()`. It is
  distinct from `metadata.load` (which supplies finished segments and skips `build_metadata`) and
  composes with `metadata.save`.
- **Standalone:** `data_loader.load_selected` yields the selected `ScenarioView`s for ad-hoc use.

No new scene abstraction is introduced. For CARLA, the dataset is the materialized recipe, so every
one of its scenarios is already the selected set. Within-clip frame-window restriction for NuRec is
carried in the selection file but not yet enforced on the view; `build_metadata` re-finds the
window on the full scene.

## Environments

Scenic is isolated in its own conda env (`avsec-scenic`; a `trimesh<5` conflict). Only the scripts
that parse or run Scenic (`sample_scene.py`) run there; `materialize.py`, `nurec_filter_scenes.py`,
`data_loader.py`, and the attack pipeline run in the project env. The JSON files (scene config,
selection) are the cross-environment boundary.

## Runnable example — the white-box stop-sign patch

**CARLA (generate):**

```bash
# Scenic env: sample scene configurations from the scenario
conda run -n avsec-scenic python scripts/scenario/sample_scene.py \
    configs/scenario/stop_sign_approach.scenic \
    --map data/carla_maps/Town10HD_Opt.xodr --count 4 --out results/_scenes

# project env: compile a sampled scene into a CARLA dataset recipe
python scripts/scenario/materialize.py \
    --scene results/_scenes/stop_sign_approach_000.json \
    --out-dataset configs/dataset/scenic_stop_sign_town10.yaml

# run the attack against that dataset (its scenarios are the selected set)
avsectester prepare configs/runs/scenic_stop_sign_patch_modular_town10.yaml
```

**NuRec (filter):**

```bash
# project env: filter a NuRec corpus into a selection of scenes + frame windows
python scripts/scenario/nurec_filter_scenes.py \
    configs/runs/nurec_stop_sign_patch_modular_2601.yaml \
    --out results/_scenes/nurec_stop_sign.selection.json

# point the run config at the selection; the attack annotates only those scenes
#   metadata:
#     select: results/_scenes/nurec_stop_sign.selection.json
avsectester prepare configs/runs/nurec_stop_sign_patch_modular_2601.yaml
```

## Not yet implemented

- **CARLA Stage 1 is two env-split scripts** (`sample_scene.py` + `materialize.py`), not a single
  `carla_sample_scenes.py`; the recorded route is the materialized approach-and-stop trajectory
  rather than a route captured from a live normal run, and the end-to-end CARLA generation has not
  been validated against a running CARLA server.
- **NuRec frame-window restriction is not enforced.** The `[start, stop]` window is recorded in the
  selection file but the loaded `ScenarioView` still spans the whole clip; `build_metadata` re-finds
  the window on the full scene.
- **Match parameters are not derived from the `.scenic`.** `nurec_filter_scenes.py` takes the target
  kind and approach range as CLI arguments; a `.scenic`-to-match-spec step (using Scenic's parser)
  is future work.
- **One scenario so far:** the white-box stop-sign patch (`stop_sign_approach.scenic`).
