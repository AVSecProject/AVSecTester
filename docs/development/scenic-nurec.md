# Bridging Scenic to NuRec (scenario description as a filter)

Status: design. Companion to [scenic.md](scenic.md), which covers the generative CARLA path.

## Goal

Realize one scenario two ways, around a single shared requirement (the attack's selector):

- **CARLA (generative, done):** Scenic places a scene that satisfies the requirement → a recipe.
- **NuRec (query, this plan):** the same requirement *filters* a corpus of recordings, selecting
  the **scenes and frame intervals** that satisfy it.

Both yield a dataset the existing experiment pipeline runs on. The requirement is defined once (in
the attack's selector); Scenic is its generative twin, not its parameters.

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

## Two realizations of one scenario

The scenario "an ego approaching a stop sign" has two realizations, and the **requirement** that
unifies them is the attack's selector `select_stop_approach` — the dataset-agnostic predicate over
`scenario_map` + ego route (see [metabuilder](../../avsectester/implemented_attacks/stop_sign_patch_attack/metabuilder.py)):

```
                        the scenario requirement  (select_stop_approach + the attack's params)
                                   /                                   \
     CARLA (generate, done):                              NuRec (select, this plan):
       .scenic places the ego approaching a sign            scripts/scenario/filter_nurec.py
       → sample_scene → materialize → CarlaDataset          runs the attack's selection over every
       (the scene satisfies the requirement by              NuRec scene; keeps the scenes/frames it
        construction)                                        matches
                                                               ▼
                                            <selected>.metadata.json  (scene_id, start, stop, labels)
                                            → run the NuRec experiment via metadata.load
```

**Scenic carries no attack parameters** (it describes the scene geometry only). So the NuRec filter
is driven by the **attack's** requirement, not by the `.scenic`:

- **The filter is the attack's selector.** `select_stop_approach` already reads only the
  `ScenarioView` (`scenario_map` + `frames` + `frame_data`) and is parameterized by the attack
  config (`approach_m`, `min_approach_m`, `hold_steps`). It runs unchanged on NuRec. Factor it into
  a small standalone callable so a tool can invoke it without constructing an attack run; no change
  to its logic or to CARLA behavior.
- **`filter_nurec.py` (project env).** Given a `NuRecDataset` and the attack's selection params:
  for each scene build a `ScenarioView`, run the selector, and collect the matches as
  `AttackSegment`s → a `metadata` file (and/or a trimmed `NuRecDataset` config pinning the selected
  scene ids). This is the reusable "query result."
- **Where Scenic fits.** The `.scenic` is the *generative* twin of the same scenario; it does not
  parameterize the filter. The link between the two sides is the shared requirement
  (`select_stop_approach`), so a scenario defined once has both a CARLA realization (Scenic places
  it) and a NuRec realization (the filter finds it).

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

1. **Expose the selector** — factor `select_stop_approach` into a standalone callable invocable on
   a `ScenarioView` without constructing an attack run; no change to its logic, its attack-config
   parameters, or CARLA behavior. Unit-test on a synthetic `ScenarioMap` + route.
2. **`filter_nurec.py`** — a `NuRecDataset` + the attack's selection params → a `metadata` file of
   `(scene_id, start, stop)` matches (+ optional trimmed dataset config).
3. **Validate on a real NuRec release** — curate the selected set; run the existing NuRec
   stop-sign experiment via `metadata.load` on the curated selection.
