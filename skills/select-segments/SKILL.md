---
name: select-segments
description: Generate a committed segment file from a selection config with avsec segments select.
---

# Select scenario segments

A run config references a segment JSON under `configs/segments/`. Generate that file from a
selection config; a run never selects segments itself.

## When to use

When a run needs scenario windows that no existing `configs/segments/*.json` provides, or after a
selection config or its dataset changes.

## Prerequisites

- A selection config under `configs/selection/` (its `type:` names a selector).
- The dataset it points at exposes a recorded ego trajectory (`recorded_ego`). Route-based
  selectors reject a dataset whose `recorded_ego` is empty, so the scenario's ego motion must be a
  prescribed trajectory, not open-loop control.

## Steps

```bash
avsec segments select configs/selection/<name>.yaml --output configs/segments/<name>.json
```

The `--output` path must not already exist. The command prints the scenario and segment counts per
part and the written file path.

## Verify

- The segment JSON exists and its `type:` paths load: run the `run-ci-checks` skill, which includes
  the bundled-configuration load test.

## Known failure modes

- `Segment file already exists`: choose a new `--output` path or remove the stale file first.
- Empty result or a route selector error: the dataset has no prescribed ego trajectory; use a
  dataset whose scenario defines one.
