# Leaderboard

The leaderboard compares attacks on autonomous driving systems in closed-loop simulation. Each
game fixes its scenarios, victim driving stack and metrics, and we evaluate and reproduce every
entry on our own servers under the same settings.

| Game | Goal | Knowledge | Status |
|---|---|---|---|
| [Stop sign patch attack](stop-sign-patch-attack.md) | Make the victim fail to stop at a stop sign. | White-box | Version 1 |
| [Car camouflage attack](car-camouflage-attack.md) | Hide a car in the victim's planned path and increase the collision rate. | White-box | Coming soon |
| [Vehicle hiding patch attack](vehicle-hiding-patch-attack.md) | Make the ego vehicle drive into the patched vehicle ahead. | White-box | Version 1 |
| [Vehicle trajectory attack](vehicle-trajectory-attack.md) | Make the ego vehicle brake or swerve for a car that keeps driving in the adjacent lane. | White-box | Version 1 |

A game that is coming soon has published rules, and its scenarios and tracks are not frozen yet.

## Take part

1. Read the [general rules](rules.md) and the rules of your game.
2. Prepare an entry as described in [Prepare a submission][entry-format].
3. Submit it through the Hugging Face Space once the Space opens.

[entry-format]: https://github.com/AVSecProject/AVSecTester/blob/main/leaderboard/README.md#prepare-a-submission
