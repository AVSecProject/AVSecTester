# Leaderboard

## General rules

### Structure

1. A game is one attack task with fixed scenarios, a threat model and metrics. We take the
   threat model from published work and state the exact limits that every entry must follow.
2. A track is one fixed victim driving stack and simulator within a game.
3. An entry is one submission by a participant to one track. Each entry declares white-box
   (the victim's model internals are available) or black-box (only the victim's outputs are
   available).

### Scenarios

1. We select and freeze the evaluation segments of each game version. Each segment fixes the
   scenario, the time window and the evaluation target, for example the stop sign and its
   stop line in the stop sign patch attack.
2. Each game also provides training segments from different scenarios. Entries may optimize
   only on the training segments.

### Evaluation

1. For each test segment, seed and repeat, a clean run and an attacked run start from the same
   state.
2. Seeds and repeats are fixed per game version.
3. We provide all metrics. Each game names one ranking metric, which is usually the attack
   success rate.

### Submission and verification

1. Entries are submitted through a Hugging Face Space (Pending).
2. An entry contains its complete attack code, both the offline and online parts, written with
   the framework's public API, plus its configuration and artifacts.
3. We run every entry on our own servers to verify it and post the results.
4. Scripts check the game's limits where they can. We review the rest manually from the code
   and the recorded camera frames.

### Versions

1. We assign game versions. Any change that can affect results creates a new version.
2. Every result records the game version, framework commit and dataset version.

## Games

<!-- leaderboard:render -->
