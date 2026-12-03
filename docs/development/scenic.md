# Scenic-driven attack scenarios

Describe an attack scenario in [Scenic](https://scenic-lang.org/) and realize it two ways:
**generate** it in CARLA, or **find** it in recorded NuRec. Both produce a `ScenarioView` that the
attack's selector (`metabuilder`) and the attack consume unchanged. First example: the white-box
stop-sign patch.

## Pipeline

```
Scenic .scenic  →  scenario geometry (ego pose + approached stop line)
   ├── CARLA (generate):  sample_scene.py → materialize.py → CarlaDataset recipe
   └── NuRec (find):      filter_nurec.py runs the attack's selector over recordings → scenes+frames
                                   ▼
                             ScenarioView  (CARLA: formed by sim replay; NuRec: read from the recording)
                                   ▼
                metabuilder (select_stop_approach) + attack        (unchanged)
```

## Roles, kept separate

- **`.scenic` — scene geometry only.** The only attack-specific piece, but it carries **no attack
  parameters** (Scenic cannot do selection or optimization). For the stop sign it selects an
  intersection with an OpenDRIVE stop sign (signal type `206`), picks an incoming lane (each ends
  at a stop line), places the ego on it facing the sign, and emits the ego pose + `stop_line_point`.
- **The scripts are general.** `sample_scene.py` compiles any `.scenic` → ego pose + geometry JSON.
  `materialize.py` compiles any scene → a `CarlaDataset` recipe, offline; its reference-route
  parameters (`--approach-behavior`, `--cruise-mps`, `--hold-steps`, `--target-kind`) are its own.
- **The attack owns its parameters** (selection window, hold, patch size) and resolves the target
  geometry from the map; it never reads Scenic.

## Two faces of one scenario

Scenic **constructs** the scenario (CARLA); `metabuilder.select_stop_approach` **finds** it (NuRec)
— the same requirement, two realizations. The selector is dataset-agnostic: it reads only the
`ScenarioView` (`scenario_map` + `frames` + `frame_data`), so it runs identically on both. Scenic is
generative (one sampled geometry → build a scene) and cannot be laid onto a fixed recording, so
NuRec selection *is* the selector applied across recordings, not a separate Scenic step.

## Key facts

- **Scenic parses stop signs:** `signal.type == "206"`, and `signal.openDriveID` equals the CARLA
  landmark id and the `read_opendrive` control id (`946/947/948` on `Town10HD_Opt`). It does not
  expose a signal's position, so the scene emits `stop_line_point` and the map resolves the control.
- **The CARLA route is prescribed, not AV-driven.** `generate_frame_data` replays the recipe's
  `motion.ego` (it does not drive the AV stack), so `materialize` authors the approach-and-stop
  route — the recorded route the selector sees, the CARLA analogue of NuRec's recorded route.
- **Building the CARLA dataset needs no live CARLA:** `materialize` uses only `read_opendrive`
  (offline) + geometry. A server is needed only to run the experiment.
- **NuRec maps carry stop lines** (`read_clipgt` → the same `ScenarioMap` type), so the selector
  filters them the same way.

## Environments

Scenic installs in its own conda env (`avsec-scenic`; a `trimesh<5` conflict), and only
`sample_scene.py` imports it. `materialize.py`, `filter_nurec.py` and the run use the project env.

## Run it (CARLA)

```bash
# Step A (Scenic env): sample scenes
conda run -n avsec-scenic python scripts/scenario/sample_scene.py \
    configs/scenario/stop_sign_approach.scenic \
    --map data/carla_maps/Town10HD_Opt.xodr --count 3 --seed 0 --out scenes
# Step B (project env, no CARLA server): scene -> recipe
python scripts/scenario/materialize.py --scene scenes/stop_sign_approach_000.json \
    --map-name Town10HD_Opt --town-xodr data/carla_maps/Town10HD_Opt.xodr
# then run configs/runs/<name>.yaml as any experiment (needs the CARLA server)
```

Each sampled scene satisfies the requirement by construction: the ego sits 15–45 m back from a
stop sign's stop line on an incoming lane, facing it.

## NuRec filter

`scripts/scenario/filter_nurec.py` runs the attack's selector (`build_metadata` →
`select_stop_approach`) over every scene of a `NuRecDataset` and writes the matches as an
`avsectester.metadata` file of `(scenario_id, start, stop)` segments, consumed by a run through the
`metadata.load` seam:

```bash
python scripts/scenario/filter_nurec.py configs/runs/nurec_stop_sign_patch_modular_2601.yaml \
    --attack clean --seed 0 --out selected/nurec_stop_sign.metadata.json
```

Selection is **read-only** — it needs the recorded ego route + map, not a rollout, so no CARLA
server. This is the *selection* realization of the scenario: the selector `select_stop_approach` is
step 1 (it runs only during selection, never in the attack's run path), and `metadata.load` lets the
run consume its result without re-selecting. Tested on in-memory stop-approach fakes
(`tests/core/scenario/test_filter_nurec.py`); the end-to-end filter over a real release is validated
when NuRec data is present (none on this host yet). Perturbing a recording's objects (treating it as
a mutable scene, like CARLA spawn) is future work; this covers selection only.

## Notes

- Maps are CARLA-exported OpenDRIVE (`scripts/preparation/export_carla_maps.py`), read by
  `read_opendrive` in framework-world coordinates (y-mirrored from CARLA native).
- A future town with degraded OpenDRIVE signs (no `face_center` pose/extent) would need the sign
  read from the placed CARLA actor; `Town10HD_Opt` exports clean signs.
