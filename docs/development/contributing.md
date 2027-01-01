# Contributing

> **Audience:** Code, test and documentation contributors.
>
> **Outcome:** Follow package boundaries and contribution rules.
>
> **Prerequisites:** [Architecture](../concepts/architecture.md).

## Design principles

Use native simulator and model implementations behind framework interfaces. Keep selection,
preparation, per-run state and recorded evidence in their owning components. The
[architecture](../concepts/architecture.md) defines package roles and isolation guarantees.

## Repository layout

| Path | Content |
|---|---|
| `configs/` | Supplied experiment configurations |
| `scenarios/` | Supplied scenario programs and recipe templates for offline generation |
| `ros/` | ROS 2 packages installed into the derived Autoware image |
| `leaderboard/` | Leaderboard games, published results and submission tools, built on the framework's public API |
| `scripts/` | Preparation, validation, visualization and development commands |
| `scripts/website/` | Site build hooks, built-site checks and homepage media tools |
| `tests/` | Core, native and opt-in external checks |
| `docs/` | Guides, examples and references |
| `models/` | Model weight locations. Weights are downloaded, not tracked |
| `third_party/` | External implementation checkouts |
| `website/` | Site configuration, pinned build dependencies, homepage source and media |
| `.claude/skills/` | Agent procedures for recurring tasks |

The framework package layout and import direction are defined in
[dependency layers](../concepts/architecture.md#dependency-layers).

## Add a component

There are two isolated places to add an implementation, and neither requires editing a core file.
Choose by whether the implementation ships with the framework.

**Out of tree (preferred for user work).** Implement the component's public interface in your own
package below the checkout root and reference it from a configuration as `package.module:Name`.
You edit nothing in `avsectester/`. See
[User packages](../getting-started/installation.md#user-packages).

**In tree (a new built-in).** Every component package keeps its contracts (base classes and
shared machinery) at its top level and its concrete implementations in an `implemented/`
subpackage. Add and edit a built-in only under `implemented/`. The files outside it define the
interfaces and do not change to admit a new implementation.

| Component | Add implementations under |
|---|---|
| Attacks | `avsectester/attacks/implemented/` |
| Datasets | `avsectester/datasets/implemented/` |
| Simulators | `avsectester/closed_loop/simulators/implemented/` |
| Driving systems | `avsectester/closed_loop/avstacks/implemented/` |
| General metrics | `avsectester/evaluation/implemented/` |
| Selectors | `avsectester/selection/implemented/` |

Implement the component's public interface in its own module or package there and reference it
from a configuration through a type path. The
[dependency layers](../concepts/architecture.md#dependency-layers) place each `implemented/`
package at its component's layer, so an implementation may use the framework services its
interface allows. See [attacks](../guides/attacks.md), [simulators](../guides/simulators.md),
[driving systems](../guides/driving-systems.md) and [datasets](../guides/datasets.md).

Metrics have two homes by scope. A metric that is useful across experiments is a general metric
under `evaluation/implemented/`. A metric that only interprets one attack's result lives with that
attack under `attacks/implemented/<attack>/`, referenced from a configuration by its type path.
Attack-specific metrics never go in `evaluation/`.

### What a built-in may change outside `implemented/`

A built-in adds files under `implemented/` and changes nothing else, with two optional
exceptions:

- A **short type name**. A full type path such as
  `avsectester.selection.implemented.general:WindowSelector` needs no edit. To also accept the
  short form `type: WindowSelector`, add one line to `_BUILTINS` in
  `avsectester/experiment/type_registry.py`. Attacks need no entry because they are discovered by
  folder.
- An **optional dependency**. If the implementation imports an optional SDK, model or GPU package
  such as CARLA, Torch or Scenic, register its module prefix in `OPTIONAL_DEPENDENCY_OWNERS` in
  `tests/core/test_architecture.py`. Otherwise the architecture test rejects the import.

Component package roots export contracts only and never re-export a built-in. Reference a built-in
by its type path or import it from its module under `implemented/`.

## Tests and CI

Follow [Writing tests](../../tests/README.md#writing-tests). The
[test guide](../../tests/README.md) owns commands, prerequisites, optional external checks and
CI job descriptions.

## Documentation rules

Consult this table before adding information. Keep the complete explanation in its owner
document. Elsewhere use one sentence and a link.

| Information | Owner document |
|---|---|
| YAML keys and defaults, device and time_step injection, paths and recording defaults | [Configuration reference](../reference/configuration.md) |
| Saved-preparation compatibility | [Configuration reference](../reference/configuration.md#saved-preparation-compatibility) |
| CLI commands, options, exit codes, output layout and automatic services | [CLI reference](../reference/cli.md) |
| Decision order, hook stages, action semantics, record types and `RunLog` | [Runtime reference](../reference/runtime.md) |
| Signatures, errors, formulas, map formats and custom-component extension contracts | [Python API reference](../reference/python-api.md) |
| Terms, package roles, dependency layers, architecture figure, isolation and world ownership | [Architecture](../concepts/architecture.md) |
| Simulation options, their limitations and supported dataset, simulator and driving-system combinations | [Architecture](../concepts/architecture.md) |
| Installation, images, Compose, `.env` and model/trafficsim weights | [Installation](../getting-started/installation.md) |
| First CARLA and NuRec runs | [Quickstart](../getting-started/quickstart.md) |
| Simulator behavior: insertion, occlusion, past observations, traffic, dynamics and navigation | [Simulators](../guides/simulators.md) |
| Driving-system behavior | [Driving systems](../guides/driving-systems.md) |
| Writing attacks, offline and online phases, deployment tick budgets and target requirements | [Implement an attack](../guides/attacks.md) |
| Segment files, selection, scenario splits and custom targets | [Segments](../guides/segments.md) |
| Optimization tools and offline reports | [Optimize attack artifacts](../guides/optimization.md) |
| Metrics, comparison-group membership and report display formats | [Evaluate experiments](../guides/evaluation.md) |
| Prepare and execute, input validation, resume and saved maps | [Experiments](../guides/experiments.md) |
| Environments and sensor and hook randomness | [Experiment environments](../guides/environments.md) |
| Datasets, semantic maps, `ScenarioStart` contents and Scenic program conventions | [Datasets and semantic maps](../guides/datasets.md) |
| Supplied configuration list and the impact-must-be-measured statement | [Supplied examples](../examples/README.md) |
| Hosted Autoware setup examples, ROS hooks and actor relocation workflow | [Hosted Autoware](../examples/hosted-autoware.md) |
| Offline Scenic generation and generated CARLA recipe workflow | [Scenic scenarios](../examples/scenic-scenarios.md) |
| Supplied attack workflows and treatment names | [Stop-sign patch attack](../examples/stop-sign-patch.md), [Physical patch](../examples/physical-patch.md), [Image object insertion](../examples/image-insertion.md), [Vehicle insertion](../examples/vehicle-insertion.md), [Phantom injection](../examples/phantom-injection.md), [Vehicle trajectory](../examples/vehicle-trajectory.md), [Sensor spoofing](../examples/sensor-spoofing.md) |
| Leaderboard games, submission format and evaluation of submissions | [Leaderboard](../../leaderboard/README.md) |
| Implemented-attack directory rules | [Attack implementations](../../avsectester/attacks/implemented/README.md) |
| Roadmap, unfinished work and Not yet implemented targets | [TODO](TODO.md) |
| Defense status | [Defenses](../guides/defenses.md) |
| Test commands, prerequisites and CI | [Tests](../../tests/README.md) |
| Steps of recurring agent tasks | [Agent skills](../../AGENTS.md#skills) |
| Site navigation | [website/mkdocs.yml](../../website/mkdocs.yml) |
| Homepage text and media | [website/content/](../../website/content/) |
| Homepage media sources | [Website media](../../scripts/README.md#website-media) |

A skill follows the same rule. It orders the steps of one task and links each rule to its owner.

Check API names, signatures, YAML keys, defaults and paths against source. Use `Simulator` for
configuration, `SimulatorRuntime` for a live world, `AVStack` for driving, `DrivingAdapter` for
bindings, `HookSet` for hooks, environment for world or sensor settings, and selector for
segment selection.

Use offline phase and online phase for attack lifecycle phases. Call an attack that uses model
gradients a white-box attack and one that only queries rollouts a black-box attack.
Identify its optimizer only by its class name, as in "algorithm used: PGD", "algorithm used: NES"
or "algorithm used: ParticleSwarm".

Use English, sentence-case headings and prose lines of at most 100 characters. Tables, code and
URLs are exempt. Task pages begin with Audience, Outcome and Prerequisites. Guides end with
Next steps.

Describe behavior and defaults. Keep measurements, investigation notes and version histories out
of the documentation. Mark missing capabilities with **Not yet implemented.** and link to a
specific heading in [TODO](TODO.md).

Self-contained examples place `<!-- runnable -->` immediately before their code fence. Python
and py blocks execute offline. Runnable YAML blocks load as complete experiment configurations.
External-service examples state their prerequisites. Other Python blocks must parse and use
resolvable framework imports.

Public modules declare `__all__`. The API reference lists exactly those names with checked
signatures. Internal modules are implementation details.

After changing a public docstring, follow the generator command in
[Repository tools](../../scripts/README.md#development-tools).

The project site publishes `docs/` under `/docs/`. The TODO page stays on GitHub, and site links
to it open on GitHub. Every published page must render correctly both on GitHub and on the
site, so use only standard Markdown and GitHub tables. Do not use Material for MkDocs syntax such
as admonitions or content tabs. Add every new docs page to `nav` in
[website/mkdocs.yml](../../website/mkdocs.yml). The strict site build fails on omitted pages. To
preview the site, create a separate virtual environment, run
`pip install -r website/requirements.txt` and then `mkdocs serve -f website/mkdocs.yml`. This is a
documentation tool and runs outside the Compose experiment services.

## Next steps

[TODO](TODO.md) lists remaining capabilities.

