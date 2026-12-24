---
name: add-attack
description: Add a built-in attack under attacks/implemented; it is auto-discovered by folder.
---

# Add an attack

An attack is a subclass of `Attack`. Built-in attacks are discovered by folder convention, so a new
one needs no registry edit.

## When to use

When adding an attack that ships with the framework. For out-of-tree work, put the attack in your
own package and reference it as `package.module:Name` from a configuration.

## Keep the attack platform-agnostic (strict module isolation)

An attack is an isolated module that reaches the rest of the framework **only through the general
interfaces**. Obey this strictly (see "Respect module isolation" in `AGENTS.md`):

- The attack must never import, name, branch on, or otherwise depend on a specific simulator,
  driving system or platform (for example CARLA, NuRec or openpilot). Go through the general
  interfaces only — the general `Camera`, `session.render` / `session.score`, `plan_composite`.
- The *same* attack and its component config must run unchanged on every compatible platform. If
  the attack would need to know which platform it is on, the design is wrong.
- Platform adaptation (for example turning a planner `trajectory` into the `actuator` commands a
  physics simulator needs) is **not** the attack's job and must not live in the attack or its
  component config. It belongs to the platform's own module — see `CarlaNuRecSimulator`, which
  embeds a `TrajectoryTracker` so it can accept `trajectory` commands
  (`avsectester/closed_loop/simulators/implemented/carla_nurec/simulator.py`).
- If the optimizer only needs a model's output on recorded/rendered frames (not to drive), use the
  simulator-dynamics-free path — render for frames, `session.score` for gradients, and
  `session.warmup_decision` for a stateful model's warm-up — so the attack never depends on whether
  the simulator can actuate the model's command.
- If a platform lacks a capability the attack needs, add it to the owning module or report it as a
  limitation — never work around it from inside the attack.

## Prerequisites

- Read the "Add a component" section of `docs/development/contributing.md` and the directory rules
  in `avsectester/attacks/implemented/README.md`.
- Know the interface in `avsectester/attacks/attack.py` (`Attack`).

## Steps

1. Create `avsectester/attacks/implemented/<folder>/` whose folder name is the snake_case of the
   attack class name (for example `MyNNAttack` lives in `my_nn_attack/`).
2. Define and export the `Attack` subclass from that package's `__init__.py`.
3. Reference it from a configuration by its class name as `type:`; discovery resolves the folder.
   A full type path also works.
4. Attack-specific metrics go beside the attack (see the `add-metric` skill), never in
   `evaluation/`.
5. Only if the implementation imports an optional dependency, register its module prefix in
   `OPTIONAL_DEPENDENCY_OWNERS` in `tests/core/test_architecture.py`.

Do not edit `type_registry.py` for a new attack; discovery handles it.

## Verify

Run the `run-ci-checks` skill. The implemented-attack tests confirm discovery and the directory
rules.

## Known failure modes

- The attack is not found by name: the folder name is not the exact snake_case of the class name,
  or the class is not exported from the folder's `__init__.py`.
