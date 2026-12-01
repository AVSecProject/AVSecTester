# Sample game specs

These are **sample** attack-game specs, not a canonical list. A game is a frozen
attack setting that the leaderboard ranks submissions on. Results are produced by
running the game and are kept off-repo (e.g. cloud storage), never committed here.

A game spec reuses AVSecTester attack-config keywords for the frozen arena and
victim, and adds leaderboard fields. Primary fields (v1):

| Field | Meaning |
|---|---|
| `game.id` | Stable game identifier |
| `game.title` | Display title |
| `game.role` | What competes: `attack` (victim fixed) or `defense` (attack fixed) |
| `dataset` | Frozen dataset (same as an attack config) |
| `split` | Frozen test cases (same as an attack config) |
| `simulator` | Frozen simulator (same as an attack config) |
| `avstack` | The fixed victim driving system (same as an attack config) |
| `score.metric` | Evaluation metric the board ranks on |
| `score.objective` | `maximize` or `minimize` |
