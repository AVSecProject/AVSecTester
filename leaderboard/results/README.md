# Sample result metadata

Each file holds the leaderboard rows for one game (matched by `game`). Only this
small **metadata** lives in the repository; the full results it points to
(report.json and run outputs) stay off-repo and are linked through `data`.

Primary fields (v1), per entry:

| Field | Meaning |
|---|---|
| `game` | Game id (matches a spec in `../games/`) |
| `entries[].name` | Submission name |
| `entries[].authors` | Authors |
| `entries[].date` | Date produced |
| `entries[].avsectester_commit` | AVSecTester commit the run used |
| `entries[].score` | Value of the game's `score.metric` |
| `entries[].data` | Off-repo link to the full results |
