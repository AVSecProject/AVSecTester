# Sample game specs

These are **sample** attack-game specs, not a canonical list. A game is a frozen
attack setting that the leaderboard ranks submissions on. Results are produced by
running the game and are kept off-repo (e.g. cloud storage), never committed here.

A game spec references the same reusable component configs as the run configs
(`configs/{dataset,simulator,avstack}/`), and adds leaderboard fields. Primary
fields (v1):

| Field | Meaning |
|---|---|
| `game.id` | Stable game identifier |
| `game.title` | Display title |
| `game.role` | What competes: `attack` (victim fixed) or `defense` (attack fixed) |
| `dataset` | Path to a frozen dataset component config |
| `split` | Frozen test cases |
| `simulator` | Path to a frozen simulator component config |
| `avstack` | Path to the fixed victim (driving-system component config) |
| `score.metric` | Evaluation metric the board ranks on |
| `score.objective` | `maximize` or `minimize` |
