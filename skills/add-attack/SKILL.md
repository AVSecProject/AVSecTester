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
