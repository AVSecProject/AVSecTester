# One-line interface — design plan

Status: **draft for review**. A host-side veneer so every common task runs in one line, plus the
delegable tasks as agent skills. It does not change the public API: the in-container `avsectester`
CLI and the Compose files stay the substrate; this layer only wraps them (no runtime patching).

## The core function

One closed-loop run is defined by three independent ingredients:

```
run  =  data (a selection / recipe)  +  AV stack  +  simulator
```

`avsec run <config>` executes exactly one such run — whatever the config says, clean or attacked.
Clean and attacked are each a run; a comparison is just two runs scored together, not the
primitive. So the primitive is **"run one config"**, and `evaluate` is the separate step that
scores one run or compares several.

## The two axes that drive orchestration

The ingredients are orthogonal — any AV stack pairs with any simulator (the repo already ships
`carla_autoware`, `nurec_…_alpamayo`, `carla_nurec_…_alpamayo`). So `avsec` infers **two
independent axes** from committed config fields and composes their lifecycles — it does not pick one
"backend" from a fixed list.

**Simulator** (`simulator.type:`) → simulator-side services:

| `simulator.type` | Services |
|---|---|
| `CarlaSimulator` | `up -d carla-server carla-experiment`, then `exec` |
| `NuRecSimulator` | `run --rm nurec-experiment …` (NRE renderer auto-managed) |
| `CarlaNuRecSimulator` | both of the above |
| `RecordedReplaySimulator` | `run --rm carla-experiment …`, no live server |

**AV stack** (`avstack.type:`) → stack-side services:

| `avstack.type` | Services |
|---|---|
| in-process (`ModularAVStack`, `RuleBasedAVStack`, `CameraForwardCollisionAVStack`, …) | none extra — runs in the experiment container |
| `ExternalAVStack` / nested `AutowareDrivingSystem` | `--profile autoware`, its ROS domain + GPU |
| `AlpamayoAVStack` | the Alpamayo renderer + its `.venv` |

The Compose action `avsec` runs is the **union** of the two rows. Everything is deterministic from
fields already in the config — no new metadata, no guessing.

## Layer 1 — the host dispatcher `bin/avsec`

A single script on the host `PATH`; pure orchestration, all real logic stays in the in-container CLI.

| Command | Design | Need it removes |
|---|---|---|
| `avsec run <config> [--gpu N] [--out DIR] [--set k=v]… [--prepared DIR] [--resume] [--reduced]` | Infer the two axes → start their union of services → map `--gpu`/env → apply `--set`/`--out` overlay (Layer 4) → invoke in-container `avsectester run` → print report paths + a one-line metric summary | The per-simulator `up`+`exec` vs `run --rm` split and the per-stack profile, all decided by hand |
| `avsec evaluate <config \| results-dir>` | Score one run, or compare runs; a results dir recovers its config from saved preparation | `docker compose exec/run … avsectester evaluate` |
| `avsec up`/`down`/`status` | Start / stop / list **only** the services `avsec` started (matched by Compose project label — never others' containers, per AGENTS.md) | `docker compose up/down` + the manual "check `docker ps` first" rule |
| `avsec nre serve\|stop`, `avsec trafficsim serve\|stop` | Host passthrough to the existing `avsectester` subcommands | Having to be inside a container to manage these |

`--reduced` applies a small `runs.decision_steps` overlay for a cheap smoke run — the AGENTS.md
"check a reduced configuration first" rule, as one flag.

## Layer 2 — fold the script grab-bag into `avsec` subcommands

Scripts stay where they are; `avsec` routes each to the right container/entrypoint, so a
`docker compose run --rm --entrypoint python <svc> -m scripts.<pkg>.<mod> …` string becomes one word.

| Command | Maps to | Need |
|---|---|---|
| `avsec prep [models\|maps\|compose-env\|autoware\|persons\|all]` | `scripts/preparation/*` (`fetch_models.sh`, `export_carla_maps.py`, `write_compose_env.sh`, `download_autoware_artifacts.py`, …) | The setup grab-bag; `all` runs the baseline set and skips present assets |
| `avsec viz labels\|augmentations\|approaches [args]` | `scripts/visualization/*` | The long `--entrypoint python -m scripts.visualization.…` strings |
| `avsec validate depth\|patch\|visibility [args]` | `scripts/validation/*` | Same, for validation scripts |
| `avsec select <config> --out FILE [match flags]` | NuRec → `scripts/scenario/nurec_filter_scenes.py` (project env) → selection file. CARLA → `sample_scene.py` (`avsec-scenic` env) then `materialize.py` (project env) → recipe | The Scenic Stage-1 two-env flow, bridged behind one command (the two envs cannot merge — `trimesh<5` pin) |

## Layer 3 — agent skills (`.claude/skills/`, repo-local)

Each skill is thin — it calls the Layer 1–2 one-liners, so agents and humans run identical paths.

| Skill | Delegable need | Calls | Guardrails (AGENTS.md) |
|---|---|---|---|
| `avsec-experiment` | "Run this and tell me whether the attack worked." | `avsec run` (`--reduced` first) → summarize metrics | Reduced run first; pick a GPU whose free memory covers the job; never touch containers it didn't start; report settings changed |
| `avsec-prepare` | "Set this machine up." | `avsec prep …` | Check what's present before downloading; idempotent |
| `scenario-select` | "Select scenes for this scenario." | `avsec select …` | Copy configs, don't edit tracked ones; respect the two-env boundary |
| `avsec-evaluate` | "Re-score this results dir." | `avsec evaluate <dir>` | Read-only on saved evidence |
| `leaderboard-entry` | "Build a leaderboard submission." | `avsec evaluate` → `leaderboard/` loaders | Use the loaders; never hand-write metrics |

## Layer 4 — configuration ergonomics

Removes the "edit several shared files by hand" need, smallest mechanism first:

1. **`--set key.path=value`** — `avsec run` merges overrides into a generated overlay **copy** under
   `results/.overlays/` (honors "copy the config, edit the copy"); nothing shared is touched.
2. **`configs/runs/<name>.local.yaml`** — per-machine overlay (git-ignored), merged on top of the
   named config; home for the recurring machine-specific values the quickstart now spreads across
   `configs/simulator/*`, `configs/avstack/*` and `.env`.
3. **`--gpu N`** — translated to the right knob per axis (CARLA server/experiment GPUs, `NUREC_GPU`,
   Autoware GPU, detector `device:`), so one flag replaces several edits.

Precedence: run config → `<name>.local.yaml` → `--set`/`--gpu`/`--out` (last wins).

## What stays unchanged

The in-container `avsectester` CLI, the Compose files, and every `scripts/*` entry point remain the
substrate; `avsec` only invokes them. This is a framework change, so it follows
[Contributing](contributing.md), landing additively under `bin/` and `.claude/skills/`.

## Open decision

Dispatcher form — **(A, recommended)** a thin `bin/avsec` **bash** wrapper (zero host Python-env
assumptions, pure orchestration) vs **(B)** a host-side mode of the `avsectester` Typer CLI (richer
`--help`, but must be importable on the host). The command surface is identical either way.

## Sequencing

1. **Layer 1** (`run`/`evaluate` + two-axis inference + `--gpu`/`--out`/`--set`) — most of the daily win.
2. **Layer 2** script subcommands.
3. **Layer 3** skills, once the one-liners exist.
4. **Layer 4** the `.local.yaml` convention and docs.
