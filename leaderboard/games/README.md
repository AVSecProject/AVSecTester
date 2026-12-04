# Game specs

A game is a frozen attack setting that the leaderboard ranks submissions on. A game spec
references the same component configs as the run configs (`configs/{dataset,simulator,avstack}/`)
and adds the leaderboard fields. The test cases come from the dataset instance, so a game does
not restate a split.

| Field | Meaning |
|---|---|
| `game.id` | Stable game identifier (matches the result doc's `game`) |
| `game.title` | Display title |
| `game.role` | What competes: `attack` (victim fixed) or `defense` (attack fixed) |
| `game.description` | A paragraph shown under the title on the site |
| `game.reference_treatment` | The unattacked baseline. The scored treatment is any other |
| `dataset` | Path to the frozen dataset component config |
| `simulator` | Path to the frozen simulator component config |
| `avstack` | Path to the fixed victim (driving-system component config) |
| `metrics[]` | One sortable column per metric |
| `metrics[].metric` | Treatment-summary field in `evaluation/report.json` (e.g. `AttackSuccess.success`) |
| `metrics[].statistic` | `true_fraction` (booleans) or `mean` |
| `metrics[].objective` | Default ranking direction: `maximize` or `minimize` |
| `metrics[].name` | Column header |

Results are produced by running a game's configuration and exporting with
`scripts.leaderboard.export_result`. The entries are committed under `website/leaderboard/` and
rendered into the Leaderboard page. The full results behind each row stay off-repo, linked from
the entry's `data`.
