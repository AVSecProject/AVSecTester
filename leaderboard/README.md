# Leaderboard maintenance

> **Audience:** Leaderboard maintainers and contributors.
>
> **Outcome:** Define and validate a leaderboard game.
>
> **Prerequisites:** [Test environment](../tests/README.md) and
> [website tools](../scripts/README.md#project-website).

## Files

```text
leaderboard/
  README.md
  __init__.py
  _yaml.py
  specification.py
  entries.py
  games/
    <game_id>/
      game.yaml
      tracks/
        <track_id>/
          dataset.yaml
          simulator.yaml
          avstack.yaml
  results/
    <game_id>.yaml
```

The site and tests use `leaderboard.load_leaderboard` to load games and their entries.
Each game must have exactly one matching results file. The loaders reject unknown fields.

## Game specification

All fields in `games/<game_id>/game.yaml` are required.

| Field | Value |
|---|---|
| `id` | Directory name, using lowercase letters, digits and underscores |
| `version` | Positive integer |
| `title` | Game name shown on the site |
| `goal` | Outcome the entry tries to achieve |
| `scenarios` | Description of the evaluation scenarios |
| `threat_model` | Mapping with a `description` and nonempty lists of `references` and `limits` |
| `divisions` | Nonempty list of `white-box` and/or `black-box`, without duplicates |
| `tracks` | Nonempty list of track specifications |
| `evaluation` | Mapping with `metrics`, `ranking` and `columns` |

### Tracks

| Field | Value |
|---|---|
| `id` | Unique within the game, using lowercase letters, digits and underscores |
| `title` | Track name shown on the site |
| `dataset_version` | Dataset release used by the track |
| `dataset`, `simulator`, `avstack` | Paths relative to `game.yaml`, within the game directory |

Keep copies of the components in the game directory. Files in `configs/` change as experiments
evolve, so each game version needs its own fixed copies. Resolve paths within each component
relative to that component's file. Increment the game version for every change that can affect
results, including changes to the frozen components.

### Evaluation

Define a nonempty `metrics` list using inline constructors in the
[framework format](../docs/reference/configuration.md#evaluation). Set `ranking` to one metric
column specification and `columns` to a list of additional metric column specifications.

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
| `baseline` | Boolean that marks a baseline |
| `game_version` | Positive integer at most the current game version |
| `framework_commit` | Full 40-character hexadecimal commit ID |
| `dataset_version` | Dataset release used for the run |
| `date` | Date in `YYYY-MM-DD` format |
| `metrics` | Mapping from metric fields to finite numbers or `null` |

For the current version, `dataset_version` must match the track and `metrics` must contain
exactly the ranking field and the fields in `columns`. The site shows current-version entries
only. It orders each track by the ranking objective and puts missing values last.

## Add a game

1. Create `games/<game_id>/` and copy the dataset, simulator and driving-system component
   files into its track directory. Update their relative paths.
2. Write `game.yaml` with initial version `1`, threat model, divisions, tracks and evaluation.
3. Add `results/<game_id>.yaml` with the game ID and `entries: []`.
4. Run the schema and site tests in the core test environment, then build and check the site
   from the repository root.

```bash
pytest tests/core/leaderboard tests/core/test_site.py -q
mkdocs build --strict -f website/mkdocs.yml
python -m scripts.website.check_site website/site
```
