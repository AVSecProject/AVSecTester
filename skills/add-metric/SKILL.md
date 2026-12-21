---
name: add-metric
description: Add an evaluation metric; general in evaluation, attack-specific beside the attack.
---

# Add an evaluation metric

A metric scores recorded run logs. Where it lives depends on whether it is general or specific to
one attack.

## When to use

When a run needs a measurement that no existing metric provides.

## Prerequisites

- Read the "Add a component" section of `docs/development/contributing.md`.
- Know the interface in `avsectester/evaluation/metric.py` (`Metric`).

## Steps

1. Decide the scope:
   - General (useful across experiments): add it under `avsectester/evaluation/implemented/`.
   - Specific to one attack: add it beside that attack at
     `avsectester/attacks/implemented/<attack>/metrics.py`. Never put an attack-specific metric in
     `evaluation/`.
2. Subclass `Metric` and implement its measurement from the run log only; a metric must not run
   extra inference.
3. Reference it from a run config's `evaluation.metrics` list by its full type path, for example
   `avsectester.attacks.implemented.<attack>.metrics:<ClassName>`. A general metric may also get a
   short `type:` name via one line in `_BUILTINS` in `avsectester/experiment/type_registry.py`.

## Verify

Run the `run-ci-checks` skill. `test_type_paths` confirms the metric's type path resolves and
`test_public_api` confirms any referenced name is public.
