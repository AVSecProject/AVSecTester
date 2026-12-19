# AVSecTester

Adversarial security testing for autonomous driving.

**Website:** [avsecproject.github.io](https://avsecproject.github.io/) ·
**Documentation:** [avsecproject.github.io/docs](https://avsecproject.github.io/docs/)

AVSecTester selects segments, prepares artifacts, executes unattacked and attacked treatments, and
evaluates saved logs. It connects simulators and driving systems through a reusable
experiment workflow.

![Framework architecture](docs/assets/architecture.png)

## Quickstart

Complete [installation](docs/getting-started/installation.md) first, including Compose settings,
the required model weights and the selected dataset.

For CARLA:

```bash
docker compose up -d carla-server carla-experiment
docker compose exec carla-experiment avsectester run configs/runs/carla_phantom.yaml
```

For NuRec:

```bash
docker compose run --rm nurec-experiment run configs/runs/nurec_stop_sign_patch_rule_based_2601.yaml
```

The [quickstart](docs/getting-started/quickstart.md) covers first runs, saved preparation and
evaluation. The [supplied configurations](docs/examples/README.md) describe the
available workflows.

## Documentation

| Goal | Document |
|---|---|
| Install images, weights and data | [Installation](docs/getting-started/installation.md) |
| Run a supplied attack workflow | [Examples](docs/examples/README.md) |
| Run CARLA with hosted Autoware | [Hosted Autoware](docs/examples/hosted-autoware.md) |
| Understand terms and dependency layers | [Architecture](docs/concepts/architecture.md) |
| Prepare, execute and resume | [Experiments](docs/guides/experiments.md) |
| Write an attack | [Attacks](docs/guides/attacks.md) |
| Integrate a driving system | [Driving systems](docs/guides/driving-systems.md) |
| Configure components | [Configuration](docs/reference/configuration.md) |
| Use commands and automatic services | [CLI](docs/reference/cli.md) |
| Look up public contracts | [Python API](docs/reference/python-api.md) |
| Submit to or maintain the leaderboard | [Leaderboard](leaderboard/README.md) |
| Contribute | [Contributing](docs/development/contributing.md) |

The [documentation index](docs/README.md) lists the full reading paths.

## Status

Choose a [simulation option](docs/concepts/architecture.md#simulation-options): AlpaSim + NuRec,
CARLA + CARLA scenarios or CARLA + NuRec. The framework supplies CARLA closed-loop simulation,
NuRec closed-loop reconstruction with optional reactive traffic, and recorded nuScenes playback.
Driving systems include `ModularAVStack`, `CameraForwardCollisionAVStack`, `AlpamayoAVStack` and
`RuleBasedAVStack`.
CARLA experiments can [host Autoware](docs/examples/hosted-autoware.md) in LiDAR mode with native
ROS 2 and read, modify and record its ROS topics. See the
[supported combinations](docs/concepts/architecture.md#supported-configurations).

Defense treatments are **Not yet implemented.** See
[defenses](docs/development/TODO.md#defenses).

## License

MIT. See [LICENSE](LICENSE).
