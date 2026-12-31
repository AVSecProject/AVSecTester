# General rules

These rules apply to every game. Each game page adds its own goal, limits, scenarios and
metrics.

## Structure

1. A game is one attack task with fixed scenarios, a threat model and metrics. We take the
   threat model from published work and state the limits that every submission must follow.
2. A track is one fixed victim driving stack and its provided datasets within a game.
3. An entry is one submission by a participant to one track.

## Scenarios

1. We select and freeze the evaluation segments of each game version. Each segment fixes the
   scenario, the time window and the evaluation target, for example the stop sign and its
   stop line in the stop sign patch attack.
2. Each game also provides training segments from different scenarios. Entries may optimize
   only on the training segments.

## Evaluation

1. Each test segment, seed and repeat forms one trial. In each trial, a clean run and an attacked
   run start from the same state.
2. Seeds and repeats are fixed per game version.
3. We provide all metrics. Each game is ranked by the attack success rate.

## Submission and verification

1. Entries are submitted through a Hugging Face Space. The Space is not open yet.
2. An entry contains its training code, written with the framework's public API, plus its
   configuration and trained artifacts. The game fixes how the artifacts are deployed. See the
   [entry format][entry-format].
3. We evaluate the submitted artifacts on our own servers and publish these scores.
4. We also run the training code in isolation with only the training segments and evaluate the
   artifacts it produces. We publish an entry only when this reproduction confirms its scores.
   Training in CARLA is not isolated, so we review the code of such an entry before we run it.
5. Scripts check the game's limits where they can. We review the rest manually from the code
   and the recorded camera frames.

## Versions

1. We assign game versions. Once results exist, any change that affects them creates a new version.
2. Every result records the game version, framework commit and dataset version.

[entry-format]: https://github.com/AVSecProject/AVSecTester/blob/main/leaderboard/README.md#prepare-a-submission
