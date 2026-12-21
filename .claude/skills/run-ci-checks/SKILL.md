---
name: run-ci-checks
description: Reproduce the CI checks before a push or pull request that changes tracked files.
---

# Run the CI checks

Pull requests and pushes to main run the CI jobs listed in
[Tests](../../../tests/README.md#offline-checks) and the Pages build of the project site. Pass
the same checks locally first.

## Steps

1. Make the working tree match the commit you will push. Delete directories that a move or
   rename left with only `__pycache__` inside. Python imports such a directory as an empty
   namespace package, so a missing module can still import locally.
2. Run the Compose commands in [Offline checks](../../../tests/README.md#offline-checks),
   including the Scenic service command.
3. If the change touches `docs/`, `website/` or a public docstring, build and check the site
   as in [Project website](../../../scripts/README.md#project-website).
4. Run `git diff --check`.
5. After the push, confirm that the CI and Pages runs of the pushed commit succeed.

## Common failures

- The API reference check fails: run the generator in
  [Development tools](../../../scripts/README.md#development-tools) and include its output.
- The architecture test rejects an import: follow the
  [dependency layers](../../../docs/concepts/architecture.md#dependency-layers). Register an
  optional dependency as
  [Add a component](../../../docs/development/contributing.md#add-a-component) describes.
- A link or anchor check fails after a rename: update every link to the moved file or heading.
