---
name: quick-run
description: Run a trimmed experiment config to verify the pipeline before a full GPU run.
---

# Quick run before a full experiment

Experiments can occupy a GPU for hours. Before starting a full run, run a trimmed copy of the config
to confirm the pipeline is wired correctly. Verify first; start the full run only when asked.

## When to use

Before any first full run of a new or changed experiment config, and after editing a dataset,
simulator, avstack or attack a run depends on.

## Prerequisites

- An experiment (run) config under `configs/runs/`.
- Its referenced component configs, data and model checkpoints are present on disk.

## Steps

1. Copy the run config and edit only the copy:

```bash
cp configs/runs/<name>.yaml configs/runs/<name>-quick.yaml
```

2. Trim the copy's `runs:` block so it finishes fast — keep one seed, no repeats, and the fewest
   treatments that exercise the path:

```yaml
runs:
  treatments:
  - name: clean
  seeds:
  - 0
  repeats: 1
  output: ../../results/<name>-quick
```

Point `segments:` at a file with few segments (or regenerate a small one with the `select-segments`
skill). Send `output:` to a throwaway directory under `results/` (gitignored).

3. Run it:

```bash
avsec run configs/runs/<name>-quick.yaml
```

## Verify

The run exits 0 and writes a report under its `output:` directory with no failed treatments.

## Known failure modes

- Do not commit the `-quick` copy or anything under `results/`; both are scratch.
- A reduced run still needs the real data and checkpoints; it only shrinks the matrix, not the
  dependencies.
