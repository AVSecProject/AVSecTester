# CLI reference

> **Audience:** Experiment operators.
>
> **Outcome:** Look up commands, options, output files and exit codes.
>
> **Prerequisites:** [Installation](../getting-started/installation.md).

## Commands

Use `avsec` for routine runs. It chooses the Compose service from the configuration, so the
commands are the same for CARLA and NuRec:

```bash
avsec run CONFIG                  # prepare, execute and evaluate an experiment
avsec run CONFIG --prepared DIR   # run using an already prepared experiment
avsec run CONFIG --resume         # continue an interrupted run
avsec evaluate CONFIG             # recompute metrics from a finished run
avsec visualize CONFIG            # render a finished run to GIFs + filmstrips
avsec segments select SELECTION --output SEGMENTS   # select scenario windows (run once)
avsec prep openpilot             # prepare local openpilot model files
avsec prep autoware-scoring      # prepare copies of Autoware models for attacks
```

`CONFIG` is a file under `configs/runs/`. Give its name, for example
`nurec_stop_sign_patch_alpamayo_2601`, or a path. Options may come before or after it.
`avsec run` starts the Compose services it needs and leaves them available for reuse. The Python
command manages NRE and traffic services for the duration of the run. Use `avsec down CONFIG` to
stop services kept by `avsec up`. See [Services](#services) and the
[quickstart](../getting-started/quickstart.md).

`--dry-run` prints the Compose commands planned for `run` or `up` without starting an experiment
or its services. It starts a short-lived metadata container to read the service plan. `--gpu N`
selects the CARLA server and experiment GPUs for a CARLA run. For NuRec it selects the experiment
GPU. A CARLA + NuRec run uses it for both. Use `--nre-gpu N` to place NRE on another GPU.

The underlying Python CLI remains available inside the experiment images. It provides these
commands:

| Command | Purpose |
|---|---|
| `prepare` | Save offline output for a later run |
| `run` | Prepare, execute and evaluate an experiment |
| `evaluate` | Evaluate saved runs |
| `nre` | Manage an NRE service |
| `trafficsim` | Manage a reactive traffic service |
| `scenic generate` | Sample and save CARLA recipes offline |
| `services` | Print a JSON service plan from an experiment or selection configuration |
| `segments select` | Select and save scenario windows |
| `version` | Show the framework version |

`avsectester services CONFIG` reads the same component files and inline component mappings as a
run. Add `--selection` for a segment selection configuration. Its JSON result names the experiment
service, launch mode, required Compose services, Autoware overlays, NRE and traffic requirements.
It does not start services or load model weights.

Set `AVSECTESTER_LOG_LEVEL` to a Python logging level such as `DEBUG` or `WARNING` to control
framework progress messages. The default is `INFO`.

`avsec visualize CONFIG` reads saved run records and writes a GIF and filmstrip for each completed
run with camera frames under `runs.output/run_animations/<treatment>/`. Frames show the planned
trajectory when the driving system produces one, and lane lines when it records them.

`avsec prep openpilot` extracts shipped ONNX models from the pinned local openpilot image and
converts them to TorchScript. Pass `--python` to select a Python environment with `torch`, `onnx`,
`onnx2torch` and `onnxruntime`. It writes files and hashes under `models/openpilot` by default.
See [Openpilot models](../getting-started/installation.md#openpilot-models).

`avsec prep autoware-scoring --data-dir DIR` converts Autoware's camera detector and neural motion
predictor to TorchScript and exports the predictor's map lines. By default it installs a temporary
Python environment. Pass `--python` to use an existing one. See
[Autoware models](../getting-started/installation.md#autoware-models-for-white-box-attacks).

## Prepare

`prepare CONFIG.yaml` saves a complete preparation and the offline HTML report in `runs.output`.
Use `--resume` to continue an interrupted preparation or to refresh a complete one, for example
after adding a seed to a [native ROS 2 run](../guides/simulators.md#native-ros-2-control). To
execute later, pass that directory to `run --prepared` with an output directory for the runs. See
[automatic local services](#automatic-local-services) for service options.

## Run

`run CONFIG.yaml` loads configuration, prepares artifacts, executes treatments and evaluates
saved evidence. It requires a nonempty attack mapping and `runs.output`. The
[configuration reference](configuration.md) describes YAML keys, defaults and
preparation compatibility.

| Option | Default | Meaning |
|---|---|---|
| `--prepared DIRECTORY` | omitted | Load a complete preparation into a fresh output directory |
| `--resume` | `false` | Continue preparation and execution in `runs.output` |

The output path must be a directory. A nonempty directory requires `--resume`. `--prepared` and
`--resume` are mutually exclusive. See [automatic local services](#automatic-local-services)
for shared service options.

### Preparation reuse

`--prepared` maps to loading a complete preparation. `--resume` continues saved preparation and
execution. See [Experiments](../guides/experiments.md#resume-interrupted-work) for validation,
resume and persistence semantics.

### Automatic local services

With reactive traffic enabled, provide its local weights when a service may need starting:

```bash
avsec run CONFIG --trafficsim-models models/alpasim-trafficsim
```

`prepare`, `run` and `segments select` share service options. When the operation needs
simulator services, they check the configured endpoints after validating configuration and
outputs. A running NuRec renderer or traffic service must contain every configured dataset
scene. A running diffusion harmonizer must serve the checkpoint named by `checkpoint_sha256`.
Compatible services are reused and left running. On a shared host, choose your own renderer and
harmonizer ports. A scene or checkpoint mismatch is an error.

Started services use their default images and an NRE cache size of two. A configured
`DiffusionHarmonizer` uses the NRE image and requires a
[local checkpoint](../getting-started/installation.md#diffusion-harmonizer)
when starting a service. `avsec run` starts CARLA Compose services when needed. See
[Installation](../getting-started/installation.md).

| Option | Default | Meaning |
|---|---|---|
| `--nre-gpu N` | `AVSECTESTER_HOST_GPU` | GPU for an automatically started NRE |
| `--nre-name NAME` | `avsectester-nre-PORT` | Name of an automatically started NRE container |
| `--nre-port PORT` | omitted | Use an NRE at `127.0.0.1:PORT` instead of the configured endpoint |
| `--trafficsim-gpu N` | `AVSECTESTER_HOST_GPU` | GPU for automatically started traffic |
| `--trafficsim-models DIR` | omitted | Local model directory required when starting traffic |
| `--trafficsim-name NAME` | `avsectester-trafficsim-PORT` | Name of an automatically started traffic container |
| `--harmonizer-gpu N` | `AVSECTESTER_HOST_GPU` | GPU for an automatically started diffusion harmonizer |
| `--harmonizer-port PORT` | omitted | Use `127.0.0.1:PORT` for the configured `DiffusionHarmonizer` |
| `--harmonizer-checkpoint PATH` | `models/harmonizer/harmonizer_nontemporal.pt` | Host checkpoint path for an automatically started harmonizer |
| `--service-timeout SECONDS` | `600` | Positive service startup timeout |

Missing services can start only on local endpoints: `127.0.0.1`, `localhost`, `0.0.0.0` or `::1`.
GPU selection uses the explicit service option or `AVSECTESTER_HOST_GPU`, which the NuRec Compose
service sets from `NUREC_GPU`. The value must be one nonnegative host GPU index. This selects the
physical device independently of the model's YAML `device` option. An automatically started NRE and
the driving model both use `NUREC_GPU` unless `--nre-gpu` selects another GPU, so choose GPUs whose
free memory covers what they run. The harmonizer uses its configured endpoint
unless `--harmonizer-port` overrides it. This option requires `DiffusionHarmonizer`. In the
CARLA Compose service, pass `--harmonizer-gpu` to start the harmonizer.

Python callers start required services themselves, for example with
[`local_services`](python-api.md#avsectesterclosed_looplocal_services).

Managed services cover the requested selection, preparation or full run. Startup, reuse and
shutdown each print a progress line. On completion, exceptions or Ctrl-C, only containers started
by this command are stopped and removed, in reverse startup order. Cleanup errors are attached to
an active exception. After a completed command they are reported without replacing its result. A
killed command can leave its exited container behind. The next start removes it, following the
[NRE rules](#nre) for existing containers.

NRE startup creates its client asset directory. Docker mounts each archive read-only at
`/mnt/nre-data/<filename>` and mounts the asset directory read-only at the same absolute client
and server path by default. An explicit `server_asset_directory` sets a different mount path.
Archive filenames must be unique. The Compose host-path and Docker access setup is described
in [Installation](../getting-started/installation.md).

The optional manual service commands below support reuse across multiple experiments.

## Evaluate

`evaluate CONFIG.yaml` reads `runs.output`, recomputes metrics and replaces evaluation outputs.
It leaves run logs and preparation unchanged. It evaluates the saved segments and scenario maps.
The dataset, model inference and simulator services are unnecessary for reevaluation.

`Metric` configuration may change before reevaluation, subject to the saved
[compatibility rules](configuration.md#saved-preparation-compatibility). Corrupt individual run
logs are recorded as failures while other runs remain available. Saved directories for removed
or unexpected treatments are reported and skipped.

Both `run` and `evaluate` print `offline_report.html` and `evaluation_report.html` paths.
Evaluate rebuilds both pages from saved files. See [Evaluation](../guides/evaluation.md) for
terminal summaries, statistics and unavailable values.

## Services

`avsec run` starts the required CARLA Compose services and leaves them running. NRE and reactive
traffic that the Python command starts automatically are scoped to that command. To keep NRE or
traffic running across experiments, use `avsec up`:

```bash
avsec up CONFIG --gpu N            # start the services this config needs, kept running for reuse
avsec up CONFIG --gpu N --models models/alpasim-trafficsim   # also pre-start reactive traffic
avsec status                       # show this checkout's Compose services
avsec down CONFIG                  # stop them again
```

`avsec down` stops only this checkout's Compose project and uses ownership-checked commands to
stop the NRE and traffic services named by `CONFIG`. It requires `COMPOSE_PROJECT_NAME` in `.env`.
If that setting is missing, regenerate `.env` with `avsec prep compose-env --force` after stopping
the old project. The `up` and `down` commands prefix local service names with a checkout identifier.
Pass the same `--nre-name` or `--trafficsim-name` to `down` if you chose a custom name for `up`.
A later `avsec run` can reuse compatible services. On a shared host, choose your own renderer port
and GPUs with enough free memory. The sections below document the individual service commands
for explicit control over their image or cache size.

## NRE

The NuRec renderer (NRE) is normally started by `avsec up` or `avsec run`. For explicit control
over the image, cache size or a dry run, use the service command directly:

```text
nre serve CONFIG --gpu N [--name NAME] [--image IMAGE] [--cache-size 2]
    [--network host|none] [--timeout 600] [--dry-run]
```
loads the configuration, starts Docker and waits for `Serving on`.

| Option | Default |
|---|---|
| `--gpu N` | required host GPU index |
| `--name NAME` | avsectester-nre-PORT |
| `--image IMAGE` | `nvcr.io/nvidia/nre/nre-ga:26.04` |
| `--cache-size K` | 2 |
| `--network NETWORK` | `host` |
| `--timeout SECONDS` | 600 |
| `--dry-run` | `false` |

The configuration must contain `NuRecDataset` and `NuRecRenderer` with a local endpoint. This
command does not validate experiment environments. Archive and asset mounts follow the
[automatic service rules](#automatic-local-services).
With `--network none`, a client sharing the renderer's Docker network namespace can reach it
over loopback.

```bash
docker compose run --rm nurec-experiment nre serve configs/runs/nurec_stop_sign_patch_alpamayo_2601.yaml --gpu N
docker compose run --rm nurec-experiment nre serve configs/runs/nurec_stop_sign_patch_alpamayo_2601.yaml --gpu N --dry-run
docker compose run --rm nurec-experiment nre stop configs/runs/nurec_stop_sign_patch_alpamayo_2601.yaml
```

`--dry-run` prints a shell-quoted Docker command without creating directories or containers and
does not require Docker on PATH. A normal launch requires Docker. An exited container with the
chosen name that an earlier AVSecTester start by the same user created is removed first. Any
other container with that name is left untouched and reported as an error. Successful startup
prints endpoint, GPU, scene count, container name and the corresponding stop command.

Startup failure or timeout includes the last 50 log lines and removes the newly created
container. The container is created without Docker's `--rm` so startup diagnostics
remain readable.

`nre stop CONFIG [--name NAME]` derives the default name from the endpoint without enumerating
dataset archives, then stops and removes that container. A missing container is an error.

## Trafficsim

```text
trafficsim serve CONFIG --gpu N --models DIR [--name NAME] [--image IMAGE] [--timeout 600] [--dry-run]
```
requires `NuRecDataset` and a configured `AlpaSimTraffic` with a local endpoint.

| Option | Default |
|---|---|
| `--gpu N` | required host GPU index |
| `--models DIR` | required model directory |
| `--name NAME` | avsectester-trafficsim-PORT |
| `--image IMAGE` | `avsectester:trafficsim` |
| `--timeout SECONDS` | 600 |
| `--dry-run` | `false` |

```bash
docker compose run --rm nurec-experiment trafficsim serve CONFIG.yaml --gpu N --models models/alpasim-trafficsim
docker compose run --rm nurec-experiment trafficsim stop CONFIG.yaml
```

Archives are mounted read-only under `/mnt/nre-data` and models at `/mnt/trafficsim-models`. The
server uses `prediction_steps=15`, `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`. Readiness
requires the CATK startup log followed by a successful metadata RPC. Startup errors, dry-run and
existing container handling follow the [NRE rules](#nre).

`trafficsim stop CONFIG [--name NAME]` derives the name without enumerating datasets, then stops
and removes that container. Use the same explicit name for serve and stop. Reactive traffic
behavior is described in [Simulators](../guides/simulators.md#reactive-traffic).

## Scenic

`scenic generate PROGRAM...` compiles and samples each Scenic program and writes a reusable
`CarlaDataset` component YAML. Run it in the
[Scenic environment](../getting-started/installation.md#scenic-environment). The destination
must be a new file. The dataset references the map directory relative to that destination.

| Option | Meaning |
|---|---|
| `--template PATH` | Recipe YAML with `time_step`, `decision_steps`, `scenario.client.map_name` and `scenario.ego`. The generator supplies the spawn and sampled actors |
| `--map-directory DIR` | Directory containing the template town's exported `.xodr` |
| `--count N` | Number of recipes per program |
| `--seed S` | Seed applied at the start of each program |
| `--output PATH` | Destination for the component YAML |

See [Generate CARLA recipes with Scenic](../guides/datasets.md#generate-carla-recipes-with-scenic)
for input and sampling rules.

## Segments

`avsec segments select SELECTION.yaml --output SEGMENTS.json` runs a selector and writes a new
segment file. The command reports scenario and segment counts for each part. The configuration
names a dataset, simulator and selector. Selectors that render use the NuRec services with the
[same options as `run`](#automatic-local-services), or a running CARLA server. The others read
recorded data and need no service. See
[Select scenario segments](../guides/segments.md) and the
[selection configuration reference](configuration.md#selection-configuration).

## Interruptions

Ctrl-C exits 130, cleans up owned containers and prints the output directory when available.
Partial reports may remain. `evaluate` regenerates them without simulation.
Checkpoint and retry behavior follow
[Resume interrupted work](../guides/experiments.md#resume-interrupted-work).

## Output layout

```text
<output>/
  preparation-progress.json
  prepared.json
  attacks/<attack>/artifacts/artifacts.pkl
  attacks/<attack>/artifacts/manifest.json
  attacks/<attack>/offline_report/report.json
  attacks/<attack>/offline_report/<table>.csv
  attacks/<attack>/offline_report/<image-or-series>.png
  attacks/<attack>/offline_report/files/
  attacks/<attack>/incomplete_offline_reports/<UTC timestamp>/
  offline_report.html
  maps/<scenario>.json
  runs/segment-<NNNNN>/seed-<S>/<treatment>/
  evaluation/report.json
  evaluation/runs.csv
  evaluation/treatment_summary.csv
  evaluation/pair_summary.csv
  evaluation/plots/
  evaluation_report.html
```

Repeated experiments add `repeat-R` between the seed and treatment directories and add
`repeat: R` to run metadata, with zero-based repeat numbers. Single runs omit both.
Repeated experiments write `evaluation/repeat_pair.csv` even when it has no data rows.

The shared segments and source provenance are in `prepared.json`. Each attack directory holds
its saved artifacts in `artifacts/` and its offline report in `offline_report/`. The artifact
directory is created when preparation has a non-`None` artifact value. A failed or interrupted
offline phase moves its partial report to `incomplete_offline_reports/` before the phase runs again.
Artifact filenames above describe the default trusted-pickle format. Attacks may override
artifact persistence, and their files stay inside `artifacts/`. Segment numbers are global unit
indexes. Each run directory contains
`manifest.json`, published Parquet step, event and capture parts, and payload shards in its
[RunLog](runtime.md#runlog). Runs with ROS topic processing also publish `messages/` parts.
Offline report content is described in
[Optimization](../guides/optimization.md), and evaluation content
in [Evaluation](../guides/evaluation.md).

Preparation manifests list attacks with saved artifacts in `attacks_with_artifacts`, in
configuration order. `preparation-progress.json` includes only completed attacks in this list.
Loading uses the list and ignores unlisted artifact directories. Manifests without this field
load artifacts for every completed attack.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Command completed without failed runs or metric errors |
| 1 | Unexpected configuration loading, selection, preparation, execution, result reading, metric evaluation or service startup/stop failure |
| 2 | Invalid command usage, configuration or segment file contents, failed segment selection, output conflict or incompatible saved preparation |
| 130 | Keyboard interruption. Available partial output is retained |

Service scene mismatch, a missing service at a nonlocal endpoint, absent `--trafficsim-models`
and invalid automatic GPU selection are configuration errors (exit 2). The explicit service
commands pass `--gpu` to Docker, whose startup failures exit 1. Container readiness and
explicit stop failures also exit 1. `evaluate` exits 1 if `prepared.json` is missing or if
expected runs without manifests are marked incomplete.

## Supplied configurations

See the complete [configuration list](../examples/README.md) and
[configuration reference](configuration.md).
