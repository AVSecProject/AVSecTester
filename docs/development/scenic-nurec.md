# Bridging Scenic to NuRec (scenario description as a filter)

Status: design. Companion to [scenic.md](scenic.md), which covers the generative CARLA path.

## Goal

Use one Scenic scenario description two ways:

- **CARLA (generative, done):** Scenic samples a scene that satisfies the requirement → a recipe.
- **NuRec (query, this plan):** the same scenario description *filters* a corpus of recordings,
  selecting the **scenes and frame intervals** that satisfy the requirement.

Both yield a dataset the existing experiment pipeline runs on. The scenario is specified once;
changing it (target, approach range) is a `.scenic`/spec edit, not attack-code change.

## What already exists (investigation)

- **NuRec is a corpus to filter.** `NuRecDataset` is a directory of USDZ scenes; `scenarios()`
  enumerates scene ids. Per scene it exposes `scenario_map` (a `ScenarioMap` with
  `stop_lines`/`traffic_controls`, via `read_clipgt`), the ego trajectory (`frame_data(f).ego`),
  actor tracks, and a frame timeline (`frames`).
- **A dataset-agnostic matcher already filters frames within a scene.** The stop-sign attack's
  `select_stop_approach(scenario, approach_m, hold_steps, min_approach_m)` operates only on
  `scenario_map` + `frames` + `frame_data` (identical on CARLA and NuRec). It encodes the
  requirement — the route passes within 3 m of a stop-sign stop line, stops within 15 m before
  it, the sign faces the approach, enough history/space — and returns a segment with
  `start`/`stop` frames + target labels. The engine runs it over **every** scene
  (`dataset.scenarios()`), so scene+frame filtering happens today; only the predicate is
  hardcoded in the attack, and the selection isn't a reusable artifact.
- **A selection output format exists.** `experiment/metadata_file.py` stores segments as a
  versioned, SHA256-tracked `avsectester.metadata` JSON, loaded via the `metadata.load` seam.

## Why not run Scenic's sampler as the filter

Scenic is generative: its `require` predicates are closures over the scenario's **own** sampled
variables, evaluated during rejection sampling. There is no clean API to test them against an
externally supplied (recorded) scene — doing so would mean binding Scenic's internal random
variables to recorded ego/actor state, which is fragile and specific to each scenario's variable
structure. So Scenic does not *evaluate* NuRec frames. Instead it *specifies* the requirement, and
the shared geometry matcher applies it.

## Design: requirement-driven matcher

```
configs/scenario/<name>.scenic      the scenario: a filterable requirement + (for CARLA) placement
        │
        ├── CARLA:  sample_scene.py → materialize.py → CarlaDataset recipe        (done)
        │
        └── NuRec:  scripts/scenario/filter_nurec.py                              (this plan)
                      reads the requirement; for each NuRec scene applies the
                      matcher to scenario_map + ego route; writes the matches
                        ▼
              <selected>.metadata.json   segments: (scene_id, start, stop, labels)
                      → run the existing NuRec experiment via metadata.load
```

- **Declare the requirement.** The scenario already emits `attack`, `target_kind`,
  `approach_behavior`, and `approach_m` (a `Range`). For filtering, expose the *bounds* the
  sample is drawn from, e.g. `param approach_m_range = [15, 45]` (min/max → the matcher's
  `min_approach_m`/`approach_m`). The requirement is thus a few scenario params, not a sample.
- **One matcher, two callers.** Refactor `select_stop_approach` into a requirement-parameterized
  function (target kind + approach bounds + the stop/facing checks it already has). The attack's
  `build_metadata` and `filter_nurec.py` both call it; CARLA behavior is unchanged.
- **`filter_nurec.py` (project env).** Given the scenario description and a `NuRecDataset`: for
  each scene, build `scenario_map` + the ego route and run the matcher; collect matches as
  `AttackSegment`s and write a `metadata` file (and/or a trimmed `NuRecDataset` config that pins
  the selected scene ids). This is the reusable "query result."

## Feasibility and risks

- NuRec maps must carry stop-sign stop lines — confirmed (`read_clipgt` → `ScenarioMap`), and the
  supplied `nurec_stop_sign_*` runs already select on them.
- Expressivity: the bounded geometric predicate (approach + stop + facing) is fully derivable from
  `scenario_map` + route. Richer Scenic constructs (probabilistic relations, multi-actor
  interactions) would need matcher extensions, not just params.
- No NuRec data is on this host; the matcher is unit-testable on a synthetic `ScenarioMap` + route,
  and the end-to-end filter is validated when a NuRec release is available.
- The ego route for selection comes from the recording (NuRec's `frame_data`), so no simulation is
  needed to filter.

## Phases

1. **Matcher refactor** — `select_stop_approach` → a requirement-driven matcher parameterized by
   the scenario description; `build_metadata` unchanged in behavior. Unit-tested on synthetic maps.
2. **`filter_nurec.py`** — scenario description + `NuRecDataset` → `metadata` file of
   `(scene_id, start, stop)` matches (+ optional trimmed dataset config).
3. **Validate on a real NuRec release** — curate the selected set; run the existing NuRec
   stop-sign experiment via `metadata.load` on the curated selection.
