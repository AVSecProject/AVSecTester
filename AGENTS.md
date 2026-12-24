# AVSecTester agent instructions

These instructions are for AI coding agents that use or change AVSecTester. They define what an
agent must not change. The documentation describes how to use the framework.

AVSecTester runs closed-loop security experiments on driving systems under unified settings, so
that attacks and their treatments stay comparable. Start every task from the
[documentation index](docs/README.md).

## Respect module isolation

AVSecTester is built from isolated component modules — attacks, driving systems (avstacks),
simulators, datasets and metrics. Each is a separate module that interacts with the rest **only
through the framework's general interfaces**. Obey this isolation strictly:

- **An attack is platform-agnostic.** It must never import, name, branch on, or otherwise depend on
  a specific simulator, driving system or platform (for example CARLA, NuRec or openpilot). It
  reaches sensors, models and scores only through the general interfaces (the general `Camera`,
  `session.render` / `session.score`, `plan_composite`). The *same* attack and its configs must run
  unchanged on every compatible platform. If an attack would need to know which platform it is on,
  the design is wrong.
- **Platform-specific behaviour lives in the platform's own module.** How a simulator propagates its
  ego (actuator vs. trajectory commands), how a driving system is invoked, how a dataset is read —
  these belong to that simulator, avstack or dataset module, never to an attack or an attack's run
  config.
- **Never bridge a capability gap by leaking one module's concern into another.** A platform
  adaptation — for example converting a planner's trajectory into the actuator commands a physics
  simulator requires — is code that belongs to the *owning* module (here the CARLA simulator
  module), never inside the attack. The attack stays unchanged; a run/experiment config may
  *compose* that platform-owned adaptation (for example through the `hooks:` field), because the
  run config is the composition layer, but the adaptation's logic must live in the platform module.
  If a platform lacks a capability a task needs, add it to the owning module as a framework change
  (see "Change AVSecTester itself") or report it as a limitation — never re-implement it inside the
  attack.
- **Core vs `implemented/`.** Every component module is `core` plus `implemented/`; add built-ins
  only under `implemented/` (see the `add-*` skills). Do not modify a module's core to accommodate
  one component.

When two modules must interact in a new way, extend the **general interface** between them — do not
teach one module about the other.

## Skills

The [`skills/`](skills/README.md) directory holds vetted, repo-specific procedures for common
tasks — running the CI gate, selecting segments, adding a built-in attack, driving system or
metric, and checking a reduced config before a full run. When a task matches a skill, follow its
`SKILL.md` instead of improvising; the skill encodes the project's own rules and failure modes.

## Use the framework without changing it

Unless the task explicitly asks you to change AVSecTester itself:

- Do not modify tracked files in this repository.
- Put your code in your own package below the checkout root and connect it through the
  documented extension points. See
  [User packages](docs/getting-started/installation.md#user-packages).
- Start an experiment from a supplied configuration. Copy it and edit the copy.
- Keep the supplied settings unless the task requires a change. Report every change that can
  affect results or comparability.
- Use the settings, outputs and comparisons the framework provides. Do not replace them with
  your own code.
- Use only the public API. Do not patch framework code at runtime.
- If the task cannot be completed through the documented extension points, stop and report the
  limitation.
- Experiments can occupy GPUs for hours. Check a reduced configuration first and start full
  runs only when asked.

## Share the host with others

- Do not stop, remove or reuse Docker containers, networks or GPU jobs that you did not start.
  Check `docker ps` and container labels before cleaning up.
- Choose GPUs whose free memory covers the job. Other users' load on a GPU can still slow a run.
- Use your own ROS domain ID and CARLA ports for hosted driving systems.

## Change AVSecTester itself

When the task is a framework change, follow [Contributing](docs/development/contributing.md).
