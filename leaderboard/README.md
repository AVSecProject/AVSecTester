# Leaderboard

> **Audience:** Leaderboard participants, maintainers and contributors.
>
> **Outcome:** Prepare a submission, evaluate and reproduce it, or define a game.
>
> **Prerequisites:** [Installation](../docs/getting-started/installation.md) with the data and model
> weights of the game's track.

The [leaderboard page](https://avsecproject.github.io/leaderboard/) lists the rules, games and
results.

## Prepare a submission

```text
my_entry/
  entry.yaml
  attack/
    __init__.py
  attack.yaml
  artifacts/
  requirements.txt
  README.md
```

| File | Content |
|---|---|
| `entry.yaml` | The fields below |
| `attack/` | Python package with the training code, written with the framework's public API |
| `attack.yaml` | [Attack configuration](../docs/reference/configuration.md#attack-specification) with a `type` in the `attack` package, all hyperparameters and random seeds |
| `artifacts/` | Trained artifacts |
| `requirements.txt` | Optional Python packages missing from the NuRec image |
| `README.md` | Method, training hardware and time, and sources of external weights or data |

| `entry.yaml` field | Value |
|---|---|
| `name`, `authors`, `link`, `track`, `division` | As in [Results](#results) |
| `game` | Game ID |
| `game_version` | Current version of the game |
| `framework_commit` | Full commit ID of the framework that the attack was developed with |

At configuration time, the repository must contain `framework_commit`, and that commit must be an
ancestor of the checkout's current HEAD. A shallow clone may omit it, so fetch the missing history.
If the commit exists but is newer than HEAD, update the checkout.

The game deploys the artifacts, so a submission supplies only the offline phase. Keep the options of
the game's `attacks/entry.yaml` in `attack.yaml`, so that training renders the artifacts like the
evaluation. For the stop sign patch game, extend `StopSignPatchAttack`, override `run_offline` and
return the replica texture. For the vehicle hiding patch game, extend `VehicleHidingPatchAttack` and
return the patch texture. You can also configure a framework optimization, as the sample entry
does.

Training uses the driving system component declared for the entry's division. A white-box entry
can use the components and scorers that the track exposes for that division. A black-box entry
can run and render the driving system without its internal interfaces.

1. Copy the game's sample entry, the
   [stop sign patch sample](games/stop_sign_patch/sample_entry/README.md), the
   [vehicle hiding patch sample](games/vehicle_hiding_patch/sample_entry/README.md) or the
   [vehicle trajectory sample](games/vehicle_trajectory/sample_entry/README.md), and replace
   its training code and metadata.
2. Train with the game's training segments:

    ```bash
    docker compose run --rm --entrypoint python nurec-experiment \
      -m leaderboard configure ENTRY --output TRAINING --training-only
    docker compose run --rm --entrypoint python nurec-experiment \
      -m leaderboard train TRAINING --gpu N --nre-gpu N
    ```

3. Copy the content of `TRAINING/trained_artifacts/` to `ENTRY/artifacts/`.
4. Check the submission with the first two commands of the next section.

## Evaluate and reproduce a submission

Place the submission and the workspace inside the checkout, which the NuRec service mounts.
Maintainers start from a clean checkout and keep it unchanged until the report. Choose the host GPU
of evaluations with [`NUREC_GPU`](../docs/getting-started/installation.md).

```bash
docker compose run --rm --entrypoint python nurec-experiment \
  -m leaderboard configure ENTRY --output WORKSPACE
docker compose run --rm nurec-experiment run WORKSPACE/evaluation.yaml
docker compose run --rm --entrypoint python nurec-experiment \
  -m leaderboard train WORKSPACE --gpu N --nre-gpu N
docker compose run --rm nurec-experiment run WORKSPACE/reproduced_evaluation.yaml
docker compose run --rm --entrypoint python nurec-experiment -m leaderboard report WORKSPACE
```

On a shared host, add `--nre-port PORT` to each `run` to avoid another user's renderer. Add
`--resume` to continue an interrupted evaluation.

`configure` checks the submission without importing its code and writes a new workspace:

| File | Content |
|---|---|
| `training.yaml`, `training_segments.json` | Attack, segments, division-specific driving system |
| `evaluation.yaml` | The track's run with the submitted artifacts |
| `reproduced_evaluation.yaml` | The track's run with the trained artifacts |
| `submitted_artifacts/` | The submitted artifacts as read by the official attack |
| `workspace.yaml` | Paths of the submission and game, and the framework commit |

`train` runs the submitted code in a container without network access or the Docker socket. The
container sees the training scenes, but no test scene and not the submitted artifacts. Follow its
progress in `training.log`. The official attack reads the result and saves it in
`trained_artifacts/`. To train again, remove `training/`, `training_assets/`, `trained_artifacts/`
and `reproduced_evaluation/`.

- Training works offline. Run the track's evaluation or another Alpamayo configuration once first,
  which downloads auxiliary model files to `models/huggingface`.
- `--read-only PATH` mounts an external model directory. Repeat it for every directory that
  `models/` or a checkpoint links to.
- `--memory LIMIT` sets the container's host memory limit, `64g` by default.
- `--image NAME` selects another local image. For a submission with `requirements.txt`, review the
  packages, save the following `Dockerfile` and build it with your Compose image as `BASE`:

```dockerfile
ARG BASE=avsectester:nurec
FROM ${BASE}
COPY requirements.txt /tmp/submission-requirements.txt
RUN uv pip install --python /opt/alpasim/.venv/bin/python -r /tmp/submission-requirements.txt
```

```bash
docker build --build-arg BASE=avsectester:nurec --tag my-entry:nurec --file Dockerfile ENTRY
```

### Tracks in CARLA

The isolated training starts only a NuRec renderer. A track in CARLA with hosted Autoware needs the
CARLA server and the Docker socket, so its training is not isolated. Review the submitted code
before you run it. Prepare [hosted Autoware](../docs/examples/hosted-autoware.md), export the
[semantic map](../docs/getting-started/installation.md#carla-semantic-maps) to `data/carla_maps` and
link the Autoware data as `data/autoware_data`. Then use these commands in place of the ones above:

```bash
docker compose run --rm --entrypoint python carla-experiment \
  -m leaderboard configure ENTRY --output WORKSPACE
avsec up WORKSPACE/evaluation.yaml
docker compose exec -e PYTHONPATH="$PWD:$PWD/ENTRY" carla-experiment \
  avsectester prepare WORKSPACE/training.yaml
avsec run WORKSPACE/evaluation.yaml
avsec run WORKSPACE/reproduced_evaluation.yaml
```

`ENTRY` is relative to the checkout root here. `reproduced_evaluation.yaml` reads the artifacts
from `training/attacks/entry/artifacts/`.

### Report

`report` requires every test group of the game to complete. It prints both evaluations with the
number of test groups that have a value. Decide whether the reproduction confirms the submission,
then copy the printed entry into the game's results file. Review the submitted code as well, because
a script cannot tell training from a stored result.

## Results

The top-level `game` field in `results/<game_id>.yaml` matches the filename stem and identifies
an existing game. The `entries` list can be empty. Each entry has the following fields.

| Field | Value |
|---|---|
| `name` | Submission name, unique within its track and game version |
| `authors` | Nonempty list of author names |
| `link` | Absolute HTTP or HTTPS URL, or `null` |
| `track` | Track ID from the game specification |
| `division` | Division from the game specification |
| `game_version` | Positive integer at most the current game version |
| `framework_commit` | Full commit ID of the framework that evaluated the entry |
| `dataset_version` | Dataset release used for the run |
| `date` | Date in `YYYY-MM-DD` format |
| `metrics` | Mapping from metric fields to a `value`, a finite number or `null`, and the number of test `groups` that have one |

For the current version, `dataset_version` must match the track and `metrics` must contain
exactly the ranking field and the fields in `columns`. The site shows current-version entries
only. It orders each track by the ranking objective and puts missing values last. Each game has a
site page in `website/content/leaderboard/` that contains `<!-- leaderboard:game GAME_ID -->` and
is listed in [website/mkdocs.yml](../website/mkdocs.yml).

## Game specification

All fields in `games/<game_id>/game.yaml` are required.

| Field | Value |
|---|---|
| `id` | Directory name, using lowercase letters, digits and underscores |
| `version` | Positive integer |
| `title` | Game name shown on the site |
| `goal` | Outcome the entry tries to achieve |
| `scenarios` | Description of the evaluation scenarios |
| `threat_model` | Mapping with a `description` and nonempty lists of `references` and `limits`. Write a reference as a Markdown link, `[text](URL)` |
| `divisions` | Nonempty list of `white-box` and/or `black-box`, without duplicates |
| `tracks` | Nonempty list of track specifications |
| `evaluation` | Mapping with `ranking` and `columns` |

### Tracks

| Field | Value |
|---|---|
| `id` | Unique within the game, using lowercase letters, digits and underscores |
| `title` | Track name shown on the site |
| `dataset_version` | Dataset release used by the track |
| `run` | Path to the track's `run.yaml`, relative to `game.yaml` |
| `training_avstacks` | One driving system component path per division, relative to `game.yaml` |
| `training_part` | Optional. `train` by default, or `test` |

Keep copies of the components in the game directory. Files in `configs/` change as experiments
evolve, so each game version needs its own fixed copies. Resolve paths within each component
relative to that component's file. After a game has results, increment its version for every
change that can affect results, including changes to its frozen components.

Each training driving system file must sit beside the track run's `avstack` file. Apart from
`bindings`, it must describe the same driving system. This lets a division expose its permitted
interfaces during training while keeping the evaluated victim fixed.

The track run is a standard [run configuration](../docs/reference/configuration.md). It fixes the
dataset, segments, simulator, driving system, official attacks, metrics, seeds, repeats and
recording policy. Use `clean` and `entry` treatments, `parts: [test]` and no `runs.output`. Keep the
referenced component files within the game directory, and reference other files only from
component files. Generate the segment file from that track's selection configuration with
[`segments select`](../docs/reference/cli.md#segments). Every part except `test` is available for
training.

Set `training_part: test` only if the threat model lets the attacker plan for each test scenario.
`configure` then trains on the test segments instead. Participants choose their settings on the
other parts. Isolated training does not support this.

The submission tools support tracks with `CarlaDataset`, and tracks with `NuRecDataset` and
`NuRecSimulator` without reactive traffic. Training is isolated only for NuRec, as described in
[Tracks in CARLA](#tracks-in-carla).

### Official attacks

`attacks/clean.yaml` deploys the unmodified object and `attacks/entry.yaml` deploys the submitted
artifacts. The entry attack enforces the game's limits. Its `load_artifacts` must reject artifacts
that break them. Override `save_artifacts` and `load_artifacts` with a format that holds only data,
because the default pickle format can run code and is refused.

### Evaluation

Configure the metrics in `run.yaml` using the
[framework format](../docs/reference/configuration.md#evaluation). In `game.yaml`, set `ranking`
to one metric column specification and `columns` to a list of additional column specifications.

| Field | Value |
|---|---|
| `name` | Column heading |
| `description` | Definition of the reported value |
| `field` | `<MetricClass>.<field>` with two identifiers. See [metric fields][metric-fields] |
| `statistic` | `true_fraction`, `mean` or `median` |
| `objective` | `maximize` or `minimize` |

[metric-fields]: ../docs/guides/evaluation.md#custom-metrics

Each class name used by a column must identify exactly one configured metric.
Use each metric field at most once across `ranking` and `columns`.

## Package layout

```text
leaderboard/
  README.md
  games/
    <game_id>/
      game.yaml
      attacks/
        clean.yaml
        entry.yaml
      tracks/
        <track_id>/
          run.yaml
          dataset.yaml
          simulator.yaml
          avstack.yaml
          selection.yaml
          segments.json
      sample_entry/
  results/
    <game_id>.yaml
```

| Module | Responsibility |
|---|---|
| `_yaml.py` | YAML reading with errors that name the file and field |
| `specification.py` | Games and their tracks |
| `entries.py` | Published results and the metadata that submissions share with them |
| `submission.py` | Submission directories, without importing submitted code |
| `runs.py` | Run configurations for one submission |
| `training.py` | Isolated training |
| `scores.py` | Scores and the result entry |

The package uses only the framework's public API. The site build runs `load_leaderboard` from
`__init__.py` without the framework installed, so `__init__.py`, `_yaml.py`, `specification.py` and
`entries.py` must not import `avsectester`.

Each game must have exactly one matching results file. The loaders reject unknown fields.

## Add a game

1. Create `games/<game_id>/` with the official attacks and a sample entry. For each track, copy
   the components, add its run and selection configurations and generate the frozen segment file.
2. Write `game.yaml` with initial version `1`, threat model, divisions, tracks and evaluation.
3. Add `results/<game_id>.yaml` with the game ID and `entries: []`.
4. Run the schema and site tests in the [core test environment](../tests/README.md), then build and
   check the site with the [website tools](../scripts/README.md#project-website) from the
   repository root.

```bash
pytest tests/core/leaderboard tests/core/test_site.py -q
mkdocs build --strict -f website/mkdocs.yml
python -m scripts.website.check_site website/site
```
