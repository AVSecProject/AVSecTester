# One-line interface — design plan

Status: **draft for review**. This plans a host-side veneer that lets every common task run in one
line, and packages the delegable tasks as agent skills. It does not change the framework's public
API: the `avsectester` CLI and the Compose files stay the stable substrate, and this layer only
wraps them.

## The problem — real needs

The core CLI is already good (`avsectester run|evaluate`, `nre serve|stop`, `trafficsim
serve|stop`, with the NuRec renderer auto-managed). The friction is everything around it:

| Need | What it takes today |
|---|---|
| Run a comparison (CARLA) | `docker compose up -d carla-server carla-experiment` then `docker compose exec carla-experiment avsectester run CONFIG` |
| Run a comparison (NuRec) | `docker compose run --rm nurec-experiment run CONFIG` |
| Run a comparison (Autoware) | Compose with `--profile autoware`; different again |
| Set GPU / endpoint / output | Hand-edit several shared component files (`configs/simulator/*`, `configs/avstack/*`) plus `.env`, then `cp` the run config |
| Prepare assets | A grab-bag: `fetch_models.sh`, `export_carla_maps.py`, `write_compose_env.sh`, `download_autoware_artifacts.py`, … each a different incantation |
| Visualize / validate | `docker compose run --rm --entrypoint python nurec-experiment -m scripts.visualization.visualize_scene_labels --usdz …` |
| Select scenarios (Scenic) | Two envs, multi-step (`sample_scene.py` in `avsec-scenic`, then `materialize.py` / `nurec_filter_scenes.py`) |

Three gaps: the **entry point differs per backend**; **scripts are only reachable through long
`docker compose run --entrypoint python -m …` strings**; and **configuration means editing
scattered files by hand**. There is no task runner and no `.claude/skills/`.

## Principles

1. **Wrap, don't replace.** The in-container `avsectester` CLI and the Compose files remain the
   substrate. This layer is additive and host-side — no runtime patching, no public-API change.
2. **One host-side line per task.** No user ever types `docker compose …` or `-m scripts.…` again.
3. **Backend is inferred, not chosen.** The dispatcher reads the config and selects the service,
   profile and lifecycle itself.
4. **Humans and agents share one substrate.** Skills (Layer 3) call the same one-line scripts a
   human would, so the two never drift.

## Layer 1 — the host dispatcher `bin/avsec`

A single script on the host `PATH`. It is pure orchestration; all real logic stays in the
in-container CLI.

### Backend inference (the heart of it)

`avsec` resolves the run config's `simulator:` component and reads its `type:`:

| Signal in the resolved config | Backend | Compose action | GPU/env mapping |
|---|---|---|---|
| `simulator.type: NuRecSimulator` | **nurec** | `run --rm nurec-experiment …` (NRE auto-managed by the CLI) | `--gpu` → `NUREC_GPU`; `device:` in the config selects the detector GPU |
| `simulator.type: CarlaSimulator` | **carla** | `up -d carla-server carla-experiment` then `exec carla-experiment …` | `--gpu` → CARLA server + experiment GPUs in Compose env |
| …with `driving_system.type: AutowareDrivingSystem` or `avstack.type: ExternalAVStack` | **autoware** | as carla, plus `--profile autoware` | plus the Autoware GPU/domain from its component file |
| dataset is a recorded/nuScenes recipe (no live server) | **recorded** | `run --rm carla-experiment …` (no server) | `device:` only |

The inference is deterministic from committed config fields — no new metadata, no guessing.

### Verbs

Each verb below lists its **design** (what it does under the hood) and the **real need** it removes.

| Command | Design | Real need it removes |
|---|---|---|
| `avsec run <config> [--gpu N] [--out DIR] [--set k=v]… [--prepared DIR] [--resume] [--reduced]` | Infer backend → ensure services → map `--gpu`/env → if `--out`/`--set`, generate an overlay copy of the config (Layer 4) → invoke in-container `avsectester run` with `--prepared`/`--resume` passed through → on success **print report paths + a one-line metric summary** | The per-backend `up`+`exec` vs `run --rm` split; remembering `--prepared`/`--resume` per backend (quickstart) |
| `avsec evaluate <config \| results-dir>` | Same inference (a results dir infers its config from saved preparation) → `avsectester evaluate` → print the summary | `docker compose exec/run … avsectester evaluate CONFIG` |
| `avsec up [carla\|nurec\|autoware]` | Start exactly that backend's services, labelled with the `avsec` Compose project | `docker compose up -d carla-server carla-experiment` |
| `avsec down` | Stop **only** services `avsec` started (matched by Compose project/label; never others' containers — AGENTS.md) | `docker compose down`, plus the manual "check `docker ps` first" rule |
| `avsec status` | List `avsec`-managed services, their GPUs, and any auto-started NRE/traffic container | `docker ps` + label inspection |
| `avsec nre serve\|stop`, `avsec trafficsim serve\|stop` | Host-side passthrough to the existing `avsectester nre/trafficsim` subcommands | Having to be inside a container to manage these |

`--reduced` sets a small `runs.decision_steps` overlay for a cheap smoke run — the AGENTS.md
"check a reduced configuration first" rule, made one flag.

## Layer 2 — fold the script grab-bag into `avsec` subcommands

The scripts stay where they are; `avsec` routes each to the right container and entrypoint, so a
`docker compose run --rm --entrypoint python <svc> -m scripts.<pkg>.<mod> …` string becomes one
word. The backend for `--entrypoint python` scripts is inferred the same way (or chosen by the
input: `--usdz` ⇒ nurec, `--nuscenes`/CARLA ⇒ carla).

| Command | Maps to | Real need |
|---|---|---|
| `avsec prep [models\|maps\|compose-env\|autoware\|persons\|all]` | `scripts/preparation/{fetch_models.sh, export_carla_maps.py, write_compose_env.sh, download_autoware_artifacts.py + extract_carla_autoware_assets.sh, extract_person_cutouts.py}` | The preparation grab-bag, each a different incantation; `all` runs the baseline set and skips present assets |
| `avsec viz labels\|augmentations\|approaches [args]` | `scripts/visualization/{visualize_scene_labels, visualize_augmentations, plot_stop_line_approaches}` | The long `--entrypoint python -m scripts.visualization.…` strings |
| `avsec validate depth\|patch\|visibility [args]` | `scripts/validation/{validate_nurec_depth, patch_hide_probe, validate_carla_visibility}` | Same, for the validation scripts |
| `avsec select <config> --out FILE [match flags]` | NuRec → `scripts/scenario/nurec_filter_scenes.py` (project env) → selection file. CARLA → `sample_scene.py` in `avsec-scenic`, then `materialize.py` (project env) → recipe | The Scenic Stage-1 two-env, multi-step flow; bridges the two envs that cannot merge (the `trimesh<5` pin) behind one command |
| `avsec media …`, `avsec apidoc` | `scripts/website/make_media.py`, `scripts/development/write_api_reference.py` | Maintainer tasks; lower priority, included for completeness |

## Layer 3 — agent skills (`.claude/skills/`, repo-local)

Package the **delegable, repeatable** tasks. Each skill is thin: it calls the Layer 1–2
one-liners, so skills and humans run identical paths. Repo-local so the team and agents share them
through git.

| Skill | Delegable need it serves | Calls | Guardrails it encodes (AGENTS.md) |
|---|---|---|---|
| `avsec-experiment` | "Run this comparison and tell me whether the attack worked." | `avsec run` (+`--reduced` first) → read report → summarize metrics | Reduced-config smoke run first; pick a GPU whose free memory covers the job (`nvidia-smi`); never stop/reuse containers it did not start; report every setting it changed |
| `avsec-prepare` | "Set this machine up to run experiments." | `avsec prep …` | Check what is already present before downloading; idempotent |
| `scenario-select` | "Select the scenes for this attack scenario." | `avsec select …` | Copy configs, don't edit tracked ones; respect the two-env boundary; selection stays lightweight (see `scenic.md`) |
| `avsec-evaluate` | "Re-score this results directory and summarize it." | `avsec evaluate <dir>` | Read-only on saved evidence |
| `leaderboard-entry` | "Build a leaderboard submission from this run." | `avsec evaluate` → the `leaderboard/` loaders (`load_game`, `load_entries`) | Use the loaders; never hand-write metric numbers |

Tasks that stay human-only: `avsec media` and website publishing (maintainer judgement, not a
repeatable delegable step).

## Layer 4 — configuration ergonomics

Removes the "edit several shared files by hand" need. Three mechanisms, smallest first:

1. **`--set key.path=value` (ad-hoc).** `avsec run` writes a generated overlay **copy** of the run
   config with the overrides merged (honoring AGENTS.md "copy the config, edit the copy"), under
   `results/.overlays/`. Nothing shared is touched. Example:
   `avsec run nurec_stop_sign_patch_modular_2601 --gpu 1 --out results/my_run --set split.train_segments=2`.
2. **`configs/runs/<name>.local.yaml` (persistent, git-ignored).** A per-machine overlay merged on
   top of the named run config, for the values that recur: GPU, endpoints, `runs.output`. This is
   the home for the machine-specific edits the quickstart currently spreads across
   `configs/simulator/*`, `configs/avstack/*` and `.env`.
3. **GPU/endpoint resolution.** `--gpu N` is translated to the correct knob per backend (CARLA
   server/experiment GPUs, `NUREC_GPU`, detector `device:`), so one flag replaces three edits.

Overlay precedence: run config → `<name>.local.yaml` → `--set`/`--gpu`/`--out` (last wins).

## What stays unchanged

- The in-container `avsectester` CLI, the Compose files, and every `scripts/*` entry point are the
  substrate; `avsec` only invokes them. No runtime patching, no public-API change.
- This is a framework change, so it follows [Contributing](contributing.md). Implementation lands
  additively under `bin/` and `.claude/skills/`; no existing tracked behavior is altered.

## Open decision

The dispatcher can be:

- **(A, recommended)** a thin `bin/avsec` **bash** wrapper — zero Python-env assumptions on the
  host, trivial to read, pure orchestration; all logic stays in the in-container CLI.
- **(B)** a new host-side mode of the `avsectester` Typer CLI that shells into Compose — one tool,
  richer `--help`, but needs the package importable on the host.

The command surface above is identical either way; the choice only affects where `avsec` lives.

## Sequencing

1. **Layer 1** (`run`/`evaluate` + backend inference + `--gpu`/`--out`/`--set`) — ~80% of the daily
   win, lowest risk, no new functionality.
2. **Layer 2** script subcommands (`prep`/`viz`/`validate`/`select`).
3. **Layer 3** skills, once the one-liners they call exist.
4. **Layer 4** the `.local.yaml` convention and docs.
