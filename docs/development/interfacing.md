# One-line interface — design plan

Status: **Layers 1–2 implemented** in `bin/avsec`; Layers 3–4 planned. A host-side veneer so every
common task runs in one line, plus the delegable tasks as agent skills. It does not change the
public API: the in-container `avsectester` CLI and the Compose files stay the substrate; this layer
only wraps them (no runtime patching).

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
| `avsec run <config> [--gpu N] [--prepared DIR] [--resume]` | Infer the two axes → start their union of services → map `--gpu`→env → invoke the in-container CLI (`avsectester run`, which prints the report paths itself); `<config>` is a name under `configs/runs/` or a path | The per-simulator `up`+`exec` vs `run --rm` split and the per-stack profile, all decided by hand |
| `avsec evaluate <config>` | Same inference → `avsectester evaluate <config>` (re-scores the saved outputs under the config's `runs.output`) | `docker compose exec/run … avsectester evaluate` |
| `avsec up <config> [--gpu N] [--models DIR]` | Infer the config and start **every internal service it needs**, kept warm for reuse: the CARLA server (Compose), the NuRec renderer (`nre serve`) and CATK reactive traffic (`trafficsim serve`, needs `--models`). The CARLA server, renderer and traffic are internal to avsectester — users never name them | Knowing which of three internal services a config needs, and the separate `nre`/`trafficsim` incantations |
| `avsec down [config]` / `avsec status` | Stop this checkout's internal services (with a config, also the renderer/traffic it started — ownership-checked) and list them — **never others' containers**, per AGENTS.md | `docker compose down/ps` + manual container bookkeeping |

A one-shot `avsec run` starts and tears down these services itself (the CLI auto-manages them);
`up` is only for keeping them warm across repeated runs, which `run` then reuses automatically.

`--gpu N` resolves to the right env knob per axis: `CARLA_SERVER_GPU`/`CARLA_EXPERIMENT_GPU` for a
CARLA server, `NUREC_GPU` for the renderer. The detector `device:` and the Autoware `gpu:` stay
config-level (reached through Layer 4 `--set`, below). `--set`/`--out`/`--reduced` require a
generated config overlay and are deferred to **Layer 4**; `avsec` reports this if they are used.

## Layer 2 — fold the script grab-bag into `avsec` subcommands

Scripts stay where they are; `avsec` routes each to the right container/entrypoint, so a
`docker compose run --rm --entrypoint python <svc> -m scripts.<pkg>.<mod> …` string becomes one word.

Read-only tools run as a disposable `run --rm --no-deps` container, so they need no running stack;
host-network mode still lets them reach a server from `avsec up`.

| Command | Maps to | Need |
|---|---|---|
| `avsec prep link <checkout-path> <external-source>` | symlinks an expected path (e.g. `data/nurec`, `models/Alpamayo-1.5-10B`) at an already-downloaded location; refuses to clobber real data; idempotent | Re-downloading assets that already live elsewhere on the host; machine paths stay out of the repo |
| `avsec prep <models\|compose-env\|ros2\|autoware-assets\|autoware-models\|maps\|persons>` | `scripts/preparation/*` — shell scripts run on the host; `maps`/`persons` run as `scripts.preparation.*` in `carla-experiment` | The setup grab-bag, each a different incantation |
| `avsec viz labels\|augmentations\|approaches [args]` | `scripts/visualization/*` (`labels` auto-routes to `nurec-experiment` when `--usdz` is given, else `carla-experiment`) | The long `--entrypoint python -m scripts.visualization.…` strings |
| `avsec validate depth\|patch\|visibility [args]` | `scripts/validation/*` (`depth`→`nurec-experiment`, the CARLA ones→`carla-experiment`) | Same, for validation scripts |
| `avsec media [args]`, `avsec apidoc` | `scripts/website/make_media.py`, `scripts/development/write_api_reference.py` | The maintainer `--entrypoint python -m …` strings |
| `avsec select [args]` | `scripts/scenario/nurec_filter_scenes.py` → selection file (guarded: this lives on the `scenic` branch; `avsec` reports if absent) | The Scenic Stage-1 flow; full CARLA/NuRec two-env bridge lands with the scenic merge |

## Worked example — white-box stop-sign patch on NuRec + Alpamayo

Using the supplied `nurec_stop_sign_patch_alpamayo_2601.yaml` (simulator `NuRecSimulator`, avstack
`AlpamayoAVStack`). It exercises the implemented layers 1–2.

Two things to know first: the config bundles seven treatments (`clean, white, black, noise, …`), so
to run only the white-box attack and its `clean` baseline you trim `runs.treatments` — and because
`--set`/`--reduced` are Layer 4 (below), you do that the documented way, by copying the config and
editing the copy. And Alpamayo is end-to-end and logs no detections, so its headline supplied attack
is black-box/NES; the `white` treatment exists and runs identically through the interface.

```bash
# 1. One-time prep. Fetch detector weights, or — if assets are already on the host —
#    link them into the paths the configs expect (idempotent, never clobbers real data):
bin/avsec prep models                                              # or skip if already present
bin/avsec prep link data/nurec            /path/to/PhysicalAI-Autonomous-Vehicles-NuRec/sample_set
bin/avsec prep link models/Alpamayo-1.5-10B  /path/to/Alpamayo-1.5-10B

# 2. White-box-only copy, kept in configs/runs/ so its relative paths resolve.
cp configs/runs/nurec_stop_sign_patch_alpamayo_2601.yaml configs/runs/my_ss_alpamayo_white.yaml
#    In the copy: keep only the `clean` and `white` entries under runs.treatments,
#    set runs.output: ../../results/my_ss_alpamayo_white, and for a smoke run runs.decision_steps: 60.

# 3a. One-shot — avsec starts the NuRec renderer, runs, and tears it down itself:
bin/avsec run my_ss_alpamayo_white --gpu 1

# 3b. Or keep the renderer warm across repeated runs (reused automatically):
bin/avsec up   my_ss_alpamayo_white --gpu 1
bin/avsec run  my_ss_alpamayo_white --gpu 1
bin/avsec down my_ss_alpamayo_white

# 4. Score and visualize; reports land under results/my_ss_alpamayo_white/.
bin/avsec evaluate my_ss_alpamayo_white
bin/avsec viz approaches configs/runs/my_ss_alpamayo_white.yaml
```

What `avsec` infers and issues (the mapping it hides):

| You type | avsec runs |
|---|---|
| `avsec up my_ss_alpamayo_white --gpu 1` | `NUREC_GPU=1 docker compose run --rm nurec-experiment nre serve configs/runs/my_ss_alpamayo_white.yaml --gpu 1` |
| `avsec run my_ss_alpamayo_white --gpu 1` | `NUREC_GPU=1 docker compose run --rm nurec-experiment run configs/runs/my_ss_alpamayo_white.yaml` |
| `avsec evaluate my_ss_alpamayo_white` | `docker compose run --rm nurec-experiment evaluate configs/runs/my_ss_alpamayo_white.yaml` |
| `avsec down my_ss_alpamayo_white` | `… nurec-experiment nre stop …`, then `docker compose -f docker-compose.yml down` |

Once Layer 4 lands, step 2's hand-edit collapses into the run line, roughly
`avsec run nurec_stop_sign_patch_alpamayo_2601 --gpu 1 --set runs.treatments='[clean,white]' --reduced`.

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

## Dispatcher form (decided)

**(A)** a thin `bin/avsec` **bash** wrapper — zero host Python-env assumptions, pure orchestration,
all logic in the in-container CLI. (The alternative, a host-side mode of the `avsectester` Typer
CLI, was set aside because it must be importable on the host.) The YAML it reads for inference is
limited to top-level scalar keys, which is all the two-axis inference needs.

## Sequencing

1. **Layer 1** (`run`/`evaluate` + two-axis inference + `--gpu`/`--out`/`--set`) — most of the daily win.
2. **Layer 2** script subcommands.
3. **Layer 3** skills, once the one-liners exist.
4. **Layer 4** the `.local.yaml` convention and docs.
