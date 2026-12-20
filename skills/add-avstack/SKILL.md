---
name: add-avstack
description: Add a built-in driving system under closed_loop/avstacks/implemented only.
---

# Add a driving system

A driving system is an `AVStack` (consume an `Observation`, optionally return a `Control`). Add a
built-in only under the `implemented/` subpackage; the core interface files do not change.

## When to use

When adding a new driving system that ships with the framework. For a one-off or out-of-tree
system, put it in your own package below the checkout and reference it as `package.module:Name` from
a configuration instead; nothing under `avsectester/` changes.

## Prerequisites

- Read the "Add a component" section of `docs/development/contributing.md`.
- Know the interface in `avsectester/closed_loop/avstacks/base.py` (`AVStack`).

## Steps

1. Create `avsectester/closed_loop/avstacks/implemented/<name>/` (or a module) and subclass
   `AVStack`, implementing `__call__` and declaring `command_modes`.
2. Reference it from a configuration by its full type path,
   `avsectester.closed_loop.avstacks.implemented.<name>:<ClassName>`.
3. Only if a short `type:` name helps, add one line to `_BUILTINS` in
   `avsectester/experiment/type_registry.py`.
4. Only if the implementation imports an optional dependency (torch, carla and the like), register
   its module prefix in `OPTIONAL_DEPENDENCY_OWNERS` in `tests/core/test_architecture.py`.

Do not edit any core file outside `implemented/` except the two optional touches above.

## Verify

Run the `run-ci-checks` skill. `test_architecture` confirms the layering and optional-dependency
ownership; `test_type_paths` confirms the type path resolves.
