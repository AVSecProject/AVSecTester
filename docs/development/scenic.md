# Scenic-driven attack scenarios

Describe an attack scenario in [Scenic](https://scenic-lang.org/) and sample CARLA scenes that
satisfy the attack's requirement. First example: the white-box stop-sign patch on CARLA.

## Design

```
configs/scenario/<name>.scenic     attack-specific: selects the scenario, places the ego,
        │                          emits scene params                      (env: avsec-scenic)
        │  Step A — scripts/scenario/sample_scene.py      (general: sample any .scenic)
        ▼
<scene>.json                       sampled params + ego start pose
        │  Step B — scripts/scenario/materialize.py       (general: scene -> recipe, offline)
        ▼
configs/dataset/<name>.yaml        CarlaDataset recipe (ego approach-and-stop route)
configs/runs/<name>.yaml           dataset + simulator + avstack + attack  → existing pipeline
```

Three roles, kept separate:

- **The `.scenic` file is the scenario** and the only attack-specific piece. It selects the
  target and places the ego so the sampled scene genuinely meets the attack's requirement, and
  emits the scenario as scene parameters. For the stop sign it picks an intersection carrying a
  stop sign (OpenDRIVE signal type `206`), picks an incoming lane (each ends at a sign's stop
  line), and puts the ego `approach_m` before it, facing the sign.
- **The scripts are general.** `sample_scene.py` compiles any `.scenic` and writes the sampled
  params + ego pose to JSON. `materialize.py` compiles any such scene into a `CarlaDataset`
  recipe. Neither is stop-sign-specific; `materialize` only follows the `approach_behavior` the
  scene names.
- **The attack stays Scenic-agnostic.** It consumes the scene only as labels (`attack`,
  `target_kind`, the resolved target id) and resolves the target's own geometry from the map.
  Scenic is an optional dependency used by `sample_scene.py` alone.

## Key facts

- **Scenic parses stop signs.** Its driving domain reads OpenDRIVE signals; a stop sign is
  `signal.type == "206"`, and `signal.openDriveID` equals the CARLA landmark id and the
  `read_opendrive` control id (`946/947/948` on `Town10HD_Opt`). It does **not** expose a
  signal's position, so the scene emits `stop_line_point` (the approached incoming lane's end)
  and `materialize` resolves the exact control from the map by that point.
- **The ego route is prescribed, not driven.** On a CARLA scenario `generate_frame_data` replays
  the recipe's `motion.ego`; it does not drive the AV stack. So `materialize` authors the ego's
  approach-and-stop trajectory (from the ego pose to the stop line) as the recipe's route — the
  recorded route the attack selects on, the CARLA analogue of NuRec's recorded route.
- **No live CARLA is needed to build the dataset.** `materialize.py` uses only `read_opendrive`
  (an offline OpenDRIVE parse) and geometry. CARLA is needed only to run the resulting experiment.

## Environments

Scenic installs in its own conda env (`avsec-scenic`) because of a `trimesh<5` conflict; only
`sample_scene.py` imports it. `materialize.py` and the run use the project env (`avsec311`).

## Run it

```bash
# Step A — in the Scenic env
conda run -n avsec-scenic python scripts/scenario/sample_scene.py \
    configs/scenario/stop_sign_approach.scenic \
    --map data/carla_maps/Town10HD_Opt.xodr --count 3 --seed 0 --out scenes
# Step B — in the project env (no CARLA server needed)
python scripts/scenario/materialize.py --scene scenes/stop_sign_approach_000.json \
    --map-name Town10HD_Opt --town-xodr data/carla_maps/Town10HD_Opt.xodr
# then run configs/runs/<name>.yaml as any other experiment (needs the CARLA server)
```

Each sampled scene satisfies the requirement by construction: the ego sits `approach_m` from a
stop sign's stop line on an incoming lane, facing it (verified across samples).

## Notes

- Maps are CARLA-exported OpenDRIVE (`scripts/preparation/export_carla_maps.py`), read by
  `read_opendrive` in framework-world coordinates (y-mirrored from CARLA native).
- A future town whose OpenDRIVE exports degraded signs (no `face_center` pose/extent) would need
  the sign read from the placed CARLA actor instead; `Town10HD_Opt` exports clean signs.
- The NuRec generative-vs-query path (Scenic as a filter over recordings) is not covered here.
