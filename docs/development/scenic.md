# Scenic-driven attack scenarios — design plan

Status: **in progress** — the design below; code is being aligned to it. Done: metabuilder is
annotate-only; `nurec_filter_scenes.py` (Stage-1 NuRec selection), `avsectester.experiment.selection`
(the selection file), `data_loader.py`, and the `metadata.select` run-config option (the run
annotates only the selected scenarios) exist and are tested on fakes. Pending: `carla_sample_scenes.py`
(CARLA Stage 1: record config + route) and precise frame-window restriction for NuRec clips.

## Background

AVSecTester tests and evaluates security designs on driving systems. A concrete use is an attack
**leaderboard**: we publish a *game* — a fixed set of scenarios plus attack-evaluation metrics —
and users implement one attack and evaluate it against the game. For that, scenarios must be
**reproducible** and defined independently of any particular attack.

## Architecture

The pipeline has two stages. A [Scenic](https://scenic-lang.org/) scenario is the single,
attack-agnostic definition; it drives Stage 1 only.

**Stage 1 — scenario selection → a reproducible dataset.** A DSL-described scenario (a `.scenic`
file) yields reproducible simulation scenarios, captured as minimal **metadata**. That metadata is a
new dataset for evaluating a group of attacks. It is produced differently per source:

- **CARLA (generate):** Scenic produces CARLA setups and runs them; we record the generated
  scenario configuration and the normal-run route as the reproducible dataset.
- **NuRec (filter):** the `.scenic` acts as a filter over collected NuRec recordings; we record the
  indices of the scenes and frames that satisfy it as the reproducible dataset.

**Stage 2 — attack (existing pipeline, unchanged).** Metadata annotation, then the offline and
online stages. A loader turns the Stage-1 dataset into `ScenarioView` objects; the attack's
`metabuilder` goes over them and labels attack-specific annotations onto scene elements, for the
offline and online stages to consume.

```
configs/scenario/<name>.scenic              attack-agnostic scene geometry
   │  Stage 1 — selection (reuses Scenic's parser / API)
   ├─ CARLA:  carla_sample_scenes.py ── run cases ──► metadata: {sim config + ego route}
   └─ NuRec:  nurec_filter_scenes.py ── filter ──────► metadata: {scene id + [start, end] frames}
   │
   │  data_loader.py  (reuses dataset ─► ScenarioView; selects by the metadata)
   ▼
   ScenarioView objects   (ego route + ScenarioMap; one interface for CARLA and NuRec)
   │  Stage 2 — attack (unchanged)
   ▼
   metabuilder (annotate only) ──► offline ──► online
```

## Components

- **`configs/scenario/<name>.scenic`** — scene geometry: the objects, their relative poses, road
  devices, distance thresholds. A lightweight definition, **not tangled with attack design**.
- **`scripts/scenario/carla_sample_scenes.py`** — takes a `.scenic`, produces a set of CARLA cases,
  runs each once in CARLA so a normal driving route is recorded, and saves the result as a metadata
  file.
- **`scripts/scenario/nurec_filter_scenes.py`** — takes a `.scenic`, parses collected NuRec data,
  and selects the sequences whose initial state satisfies the description; each match is a scene
  index plus start/end frame ids. Saves the result as a metadata file.
- **`scripts/scenario/data_loader.py`** — loads a Stage-1 metadata file plus the relevant CARLA or
  NuRec data and produces the `ScenarioView` objects the attack runs on. Selection-aware: it yields
  views only for the scenarios/frames the metadata names.
- **`metabuilder.py`** (in the attack) — takes `ScenarioView`s and labels attack-specific
  annotations on scene elements. It does **no selection** — only annotation. Downstream offline and
  online stages are unchanged.

## Reproducible-dataset metadata (minimal — never full sensor data)

One JSON schema for both sources; each entry locates one scenario sequence:

- **CARLA**: the **simulation configuration** (the `CarlaRecipe`: map, ego spawn, actors, sensors)
  plus the **ego route** from one normal run (per-decision poses + velocities). Rendering is
  re-done on demand from the configuration; the route is stored because `ScenarioView` needs it,
  NuRec provides it, and some attacks use it (so the two sources stay compatible).
- **NuRec**: the **scene index** (clipgt scene id) plus the **start/end frame ids** of the sequence.

Implemented on the existing versioned `avsectester.metadata` file, extended to carry the CARLA
configuration + route.

## Loading — reuse, do not replace

The framework already turns a dataset into `ScenarioView`s via `ClosedLoopServices.scenario(id,
seed)`. Selection only restricts *which* scenarios it is called on. Two entry points share the one
`avsectester.selection` file:

- **In a run config:** `metadata.select: <file>` makes the engine run the attack's `build_metadata`
  (annotation) over exactly the scenarios the file names, instead of every `dataset.scenarios()`.
  It is distinct from `metadata.load` (which supplies finished segments and skips `build_metadata`)
  and composes with `metadata.save`.
- **Standalone:** `data_loader.load_selected` yields the selected `ScenarioView`s (+ frame window)
  for ad-hoc use.

No new scene abstraction is introduced. For CARLA the dataset is seeded with the stored
configuration + route, so `frame_data` uses the recorded route rather than re-simulating; rendering
still re-runs the simulator on demand. (Frame-window restriction within a NuRec clip is carried in
the selection file but not yet enforced on the view — `build_metadata` currently re-finds the
window on the full scene.)

## Environments

Scenic is isolated in its own conda env (`avsec-scenic`; a `trimesh<5` conflict). The Stage-1
scripts run there (they parse and run Scenic) and write the metadata JSON; `data_loader` and the
attack pipeline run in the project env and read it. The JSON is the cross-environment boundary.

## Implementation / migration

From the current branch state:

1. Restore `metabuilder.build_metadata` as a lightweight **annotator** (label an already-selected
   `ScenarioView`; no selection, no rejection gates), and remove the misplaced
   `avsectester/scenario/stop_sign_approach.py` and `avsectester/scenario/spec.py`. **(done)**
2. Refocus `filter_nurec.py` into `nurec_filter_scenes.py` — emit scene/frame-index metadata only.
   **(done)**
3. Replace `sample_scene.py` + `materialize.py` with `carla_sample_scenes.py` — record
   `{configuration + route}`.
4. Add `data_loader.py` and the select-by-metadata option on the loading path. **(done — the
   `avsectester.selection` file, `data_loader.load_selected`, and the `metadata.select` config
   option, with the engine restricting the selection pass to the named scenarios.)**
5. Point the stop-sign run configs at a Stage-1 metadata file through `metadata.select`.

## Open items

- The CARLA normal-run route is produced by one clean pass (Scenic's CARLA behaviors or the
  AVSecTester AV); only poses + velocities are kept.
- Whether `carla_sample_scenes.py` needs the `carla` client inside `avsec-scenic`, or runs the
  normal pass through the existing AVSecTester CARLA runtime and uses Scenic only for scene
  generation.
- First scenario: the white-box stop-sign patch; the `.scenic` selects a stop-sign approach.
