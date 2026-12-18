# Documentation

Start with [installation](getting-started/installation.md) and
[quickstart](getting-started/quickstart.md). Read [architecture](concepts/architecture.md)
before extending the framework.

## Reading paths

| Goal | Reading path |
|---|---|
| Choose a simulation option | Architecture → Quickstart |
| Execute a supplied experiment | Quickstart → Examples → CLI |
| Select inputs for a comparison | Datasets → Segments → Experiments |
| Run CARLA with hosted Autoware | Installation → Hosted Autoware → Simulators |
| Write an attack | Architecture → Attacks → Optimization |
| Integrate a simulator | Simulators → Runtime → Python API |
| Integrate a driving system | Driving systems → Runtime → Python API |
| Evaluate saved records | Experiments → Evaluation → Python API |

## Documents

| Document | Purpose |
|---|---|
| [Installation](getting-started/installation.md) | Images, Compose, weights and data |
| [Quickstart](getting-started/quickstart.md) | First CARLA and NuRec runs |
| [Architecture](concepts/architecture.md) | Simulation options, terms, components, layers and isolation |
| [Datasets](guides/datasets.md) | Timelines, frame data and semantic maps |
| [Segments](guides/segments.md) | Selection, typed targets and partitions |
| [Experiments](guides/experiments.md) | Prepare, execute, resume and saved maps |
| [Attacks](guides/attacks.md) | Required targets, offline and online phases |
| [Optimization](guides/optimization.md) | Scorers, perturbations and offline reports |
| [Environments](guides/environments.md) | World and sensor environments |
| [Simulators](guides/simulators.md) | `Simulator` behavior and custom simulators |
| [Gaussian objects](guides/building-gaussian-assets.md) | Build a 3DGS insertion asset from your own images |
| [Driving systems](guides/driving-systems.md) | Supplied stacks and custom stacks |
| [Evaluation](guides/evaluation.md) | Metrics, groups, reports and plots |
| [Defenses](guides/defenses.md) | Defense integration scope |
| [Hosted Autoware](examples/hosted-autoware.md) | CARLA with native ROS 2 and topic processing |
| [Examples](examples/README.md) | All supplied configurations |
| [Configuration](reference/configuration.md) | YAML keys and defaults |
| [CLI](reference/cli.md) | Commands, options, services and outputs |
| [Runtime](reference/runtime.md) | Decision order, stages and recorded evidence |
| [Python API](reference/python-api.md) | Public signatures and constraints |
| [Contributing](development/contributing.md) | Contribution and documentation rules |
| [TODO](development/TODO.md) | Remaining capabilities |

Repository tools are indexed in [scripts](../scripts/README.md). Test commands and prerequisites
are in [tests](../tests/README.md).

See [Leaderboard](../leaderboard/README.md) to prepare, evaluate and reproduce submissions or to
define a game.

