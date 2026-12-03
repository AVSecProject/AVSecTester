# Scenic-driven attack scenarios

Describe an attack scenario once in [Scenic](https://scenic-lang.org/) and realize it two ways:
**generate** it in CARLA, or **find** it in recorded NuRec. Selection is a standalone step — the
attack never selects — so both lines hand the run a `ScenarioView` that `metabuilder` labels and
the attack consumes. First example: the white-box stop-sign patch.

## Pipeline

```
configs/scenario/<name>.scenic      scene geometry (for CARLA) + the selection requirement
   │
   ├─ CARLA (generate):  sample_scene.py ─► <scene>.json ─► materialize.py ─► CarlaDataset recipe
   │
   └─ NuRec  (find):     scenic_select_spec.py (reuses Scenic's parser) ─► SelectionSpec
                         filter_nurec.py runs scenario.stop_sign_approach.select_approaches
                         over every recording ─► avsectester.metadata file
                                   │
                                   ▼
                         run via metadata.load ─► attack (labels via metabuilder, no selection)
```

Three isolated steps: **geometry** (Scenic), **selection** (a standalone, scenario-owned selector),
and the **attack run**. The attack has no `build_metadata`; it consumes segments supplied through
the `metadata.load` seam, so selection never happens inside it.

## Selection is lightweight

The selector is deliberately **permissive**: it picks scenes where the ego route comes near a
stop-sign stop line it is heading toward — nothing more. The old `select_stop_approach` gates (a
sub-0.5 m/s stop, a facing threshold, recorded-history and deployment windows, an exact 3 m
intersection) are **removed**: whether an attack actually succeeds on a selected scene is an
*evaluation* question, and a robust attack should be less picky. Over-fitting the selector is what
made it un-generalizable.

## Components

| Component | Env | Function |
|---|---|---|
| `configs/scenario/stop_sign_approach.scenic` | avsec-scenic | The attack-specific scenario **geometry** (no attack parameters): an intersection with an OpenDRIVE stop sign (`signal.type == "206"`), an incoming lane, the ego placed facing the sign. Emits the ego pose + `stop_line_point`. Also the source the selector's spec is read from. |
| `scripts/scenario/sample_scene.py` | avsec-scenic | **CARLA Step A.** Compiles any `.scenic` and writes one JSON scene (geometry) per sample. |
| `scripts/scenario/materialize.py` | project | **CARLA Step B, offline.** Compiles a scene into a `CarlaDataset` recipe (ego spawn + reference route), resolving the target from the map by `stop_line_point`. |
| `avsectester/scenario/spec.py` | project | **The selection spec (data).** `SelectionSpec` names the scenario's selector (a `module:function`) and the lightweight params it reads (target kind, loose range, hold). The general driver dispatches on it, so scenario specifics are data, not driver code. |
| `avsectester/scenario/stop_sign_approach.py` | project | **One scenario selector (plugin).** `select_approaches(view, spec)` reads only a `ScenarioView` (ego route + `ScenarioMap`) and returns `AttackSegment`s with the stop-sign patch's labels. Dataset-agnostic (CARLA or NuRec); permissive. Other scenarios add their own selector module. |
| `scripts/scenario/scenic_select_spec.py` | avsec-scenic | **The interpreter.** Reuses Scenic's parser (`scenic.syntax.parser`) to read the `.scenic`'s target + approach range and emit a `SelectionSpec` JSON (including which selector). *(Interpreter step; `filter_nurec` also accepts defaults.)* |
| `scripts/scenario/filter_nurec.py` | project | **The general selection driver.** Resolves the selector named in the `SelectionSpec` and runs it over every scene of a `NuRecDataset`, writing the matches as an `avsectester.metadata` file. Scenario-agnostic — it never imports a specific selector. |
| `metabuilder.py` (attack) | project | Runtime/geometry helpers only — route arc-length, stop-line distances, reconstructing the sign from a segment's labels. **No selection.** |

## Run it — CARLA (generate)

```bash
# Step A — sample scenes (Scenic env)
conda run -n avsec-scenic python scripts/scenario/sample_scene.py \
    configs/scenario/stop_sign_approach.scenic \
    --map data/carla_maps/Town10HD_Opt.xodr --count 3 --seed 0 --out scenes
# Step B — scene -> CarlaDataset recipe (project env, no CARLA server)
python scripts/scenario/materialize.py --scene scenes/stop_sign_approach_000.json \
    --map-name Town10HD_Opt --town-xodr data/carla_maps/Town10HD_Opt.xodr \
    --out-dataset configs/dataset/scenic_stop_sign_town10.yaml
# Run the experiment (needs the CARLA server)
avsectester run configs/runs/scenic_stop_sign_patch_modular_town10.yaml
```

## Run it — NuRec (find)

```bash
# (optional) derive the SelectionSpec from the .scenic (Scenic env)
conda run -n avsec-scenic python scripts/scenario/scenic_select_spec.py \
    configs/scenario/stop_sign_approach.scenic --out selected/stop_sign.spec.json
# Select the matching scenes + frame windows from the corpus (project env, no CARLA server)
python scripts/scenario/filter_nurec.py configs/runs/nurec_stop_sign_patch_modular_2601.yaml \
    --spec selected/stop_sign.spec.json --seed 0 --out selected/nurec_stop_sign.metadata.json
# Run on the selection: set `metadata: {load: selected/nurec_stop_sign.metadata.json}` in the run
avsectester run configs/runs/nurec_stop_sign_patch_modular_2601.yaml
```

## Design notes

- **Scenic carries scene geometry only** and cannot do selection or optimization; the attack owns
  its parameters and resolves the target geometry from the map. Scenic is imported only by
  `sample_scene.py` and `scenic_select_spec.py`.
- **Reuse Scenic's parser, not a new one.** `scenic.syntax.parser.parse_string` turns a `.scenic`
  into an AST with no map or model loaded, so the interpreter reads the scenario's intent without
  reimplementing parsing. Scenic's *geometry* runtime needs an OpenDRIVE `Network` (which NuRec
  lacks), so the lightweight match runs over the framework's `ScenarioMap` instead.
- **One `ScenarioMap`, two directions.** CARLA (`read_opendrive`) and NuRec (`read_clipgt`) both
  produce it; the CARLA line *constructs* the approach, the selector *checks* the recorded ego
  against it — the same geometry. Selection reads only the recorded route + map, so `filter_nurec`
  needs no CARLA server.
- **Environments:** Scenic installs in `avsec-scenic` (a `trimesh<5` conflict); everything else
  uses the project env.

## Status / notes

- The attack-contract change (dropping `build_metadata`) requires the stop-sign runs to set
  `metadata.load` and migrates the attack's own selection test to the scenario selector; those are
  in progress.
- `scenic_select_spec.py` (the parser-reuse interpreter) is the remaining piece; `filter_nurec`
  already accepts a spec JSON or sensible defaults.
- Tests: `tests/core/scenario/` covers the selector and `filter_nurec` on in-memory fakes (no data
  or server). End-to-end over a real NuRec release is validated when data is present.
- Perturbing a NuRec recording's objects (treating it as a mutable scene, like CARLA spawn) is
  future work; the NuRec path here is selection only.
