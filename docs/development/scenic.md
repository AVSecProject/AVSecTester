# Scenic-driven attack scenarios

Describe an attack scenario once in [Scenic](https://scenic-lang.org/) and realize it two ways:
**generate** it in CARLA, or **find** it in recorded NuRec. Both produce a `ScenarioView` that the
attack's selector and the attack consume unchanged. First example: the white-box stop-sign patch.

## Pipeline

```
configs/scenario/<name>.scenic      scene geometry (ego pose + approached stop line)
   ├── CARLA (generate):  sample_scene.py ──► <scene>.json ──► materialize.py ──► CarlaDataset recipe
   └── NuRec  (find):     filter_nurec.py runs the attack's selector over recordings ──► metadata file
                                             │
                                             ▼
                      the run forms a ScenarioView and metabuilder + attack proceed unchanged
                      (CARLA: the sim replays the prescribed route; NuRec: reads the recording)
```

The scenario is split into isolated steps: **geometry** (Scenic), **selection** (the attack's
`select_stop_approach`, run in CARLA prepare or by `filter_nurec`), and the **attack run**. Selection
runs only in step 1; `metadata.load` lets a run consume a saved selection without re-selecting.

## Components

| Component | Env | Function |
|---|---|---|
| `configs/scenario/stop_sign_approach.scenic` | avsec-scenic | The attack-specific scenario **geometry** (no attack parameters). Picks an intersection with an OpenDRIVE stop sign (`signal.type == "206"`), an incoming lane, and places the ego on it facing the sign; emits the ego pose + `stop_line_point`. |
| `scripts/scenario/sample_scene.py` | avsec-scenic | **Step A, general.** Compiles any `.scenic` against a map and writes one JSON scene (params + ego pose) per sample. |
| `scripts/scenario/materialize.py` | project | **CARLA Step B, general, offline.** Compiles a scene into a `CarlaDataset` recipe: spawns the ego at the scene pose, resolves the target control from the map (`read_opendrive`) by `stop_line_point`, and authors the approach-and-stop reference route (its route params are CLI args, not Scenic's). |
| `scripts/scenario/filter_nurec.py` | project | **NuRec selector, general, offline.** Runs the attack's selector (`build_metadata` → `select_stop_approach`) over every scene of a `NuRecDataset` and writes the matches as an `avsectester.metadata` file of `(scenario_id, start, stop)` segments. |
| `metabuilder.select_stop_approach` (attack) | project | The dataset-agnostic **selector**: given a `ScenarioView` (`scenario_map` + ego route), find the stop-sign approach and its labels. Shared by CARLA prepare and `filter_nurec`; the attack owns its selection parameters. |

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
# Select the matching scenes + frame windows from the corpus (project env, no CARLA server)
python scripts/scenario/filter_nurec.py configs/runs/nurec_stop_sign_patch_modular_2601.yaml \
    --attack clean --seed 0 --out selected/nurec_stop_sign.metadata.json
# Run on the selection: in the NuRec run config set `metadata: {load: selected/nurec_stop_sign.metadata.json}`
avsectester run configs/runs/nurec_stop_sign_patch_modular_2601.yaml
```

## Design notes

- **Scenic carries scene geometry only** — it cannot do selection or optimization, so the attack
  owns its parameters and resolves the target's geometry from the map; Scenic is imported only by
  `sample_scene.py`. It parses stop signs as `signal.type == "206"`, whose `openDriveID` equals the
  CARLA landmark id and the `read_opendrive` control id.
- **One geometric model, two directions.** CARLA and NuRec expose the same `ScenarioMap`
  (`read_opendrive` / `read_clipgt`). The CARLA path **constructs** the approach; the NuRec selector
  **checks** the recorded ego against it — the same geometry.
- **The CARLA route is prescribed.** `generate_frame_data` replays the recipe's `motion.ego` (it
  does not drive the AV stack), so `materialize` authors the approach-and-stop route — the recorded
  route the selector sees, the analogue of NuRec's recorded route.
- **Selection is read-only** for NuRec (recorded ego route + map), so `filter_nurec` needs no server.
- **Environments:** Scenic installs in `avsec-scenic` (a `trimesh<5` conflict); everything else uses
  the project env. Building the CARLA dataset and filtering NuRec need no live CARLA.

## Notes

- Maps are CARLA-exported OpenDRIVE (`scripts/preparation/export_carla_maps.py`), read in
  framework-world coordinates (y-mirrored from CARLA native).
- A future town with degraded OpenDRIVE signs (no `face_center` pose/extent) would need the sign
  read from the placed CARLA actor; `Town10HD_Opt` exports clean signs.
- Perturbing a NuRec recording's objects (treating it as a mutable scene, like CARLA spawn) is
  future work; the NuRec path here is selection only.
- Tests: `tests/core/scenario/test_filter_nurec.py` exercises the NuRec selector on in-memory fakes
  (no data or server). End-to-end on a real NuRec release is validated when data is present.
