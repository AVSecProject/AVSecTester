---
name: run-ci-checks
description: Run AVSecTester's deterministic CI gate locally before pushing or opening a PR.
---

# Run the deterministic CI checks

Run these before `git push` or opening a PR. They mirror the CI jobs that need no GPU or renderer
and catch the breakages a refactor, rename or doc change usually introduces.

## When to use

After any change to `avsectester/`, `docs/`, `configs/`, `pyproject.toml`, or the layer table.

## Prerequisites

- Activate the project env: `conda activate avsec311`.
- Install the type checker once (a dev tool, not a project dependency):

```bash
python -m pip install mypy==1.20.2
```

## Steps

Run from the repo root:

```bash
ruff check .
python -m mypy
python -m scripts.development.write_api_reference --check
python -m pytest tests/core/test_architecture.py tests/core/test_type_paths.py \
    tests/core/test_docs.py tests/core/test_public_api.py -q
```

If `write_api_reference --check` fails, regenerate and commit the result:

```bash
python -m scripts.development.write_api_reference
```

## Known failure modes

- `pyarrow requires NumPy 2.0`: a local env mismatch only. It fails runlog, CLI and
  runnable-example tests locally but passes in CI. Not a real regression.
- `test_public_api` flags an import: a file in `leaderboard/` or `tests/` imported a non-public
  `avsectester` path. Import a declared public name instead.
- `test_architecture` layer error: a new module is missing from the layer table in
  `docs/concepts/architecture.md`, or an optional-dependency import is unregistered in
  `OPTIONAL_DEPENDENCY_OWNERS` in `tests/core/test_architecture.py`.
- A moved module keeps a relative import: resolve every relative import against the file's own
  directory after a move (single-dot `.name` must exist beside the file).
