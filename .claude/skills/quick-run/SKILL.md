---
name: quick-run
description: Check a reduced copy of a run configuration before starting a full experiment.
---

# Check a reduced configuration

Full experiments can occupy GPUs for hours. A reduced copy checks the complete workflow first.
Start the full run only when the user asks for it.

## Steps

1. Check that the data and weights that the configuration needs are installed. See
   [Installation](../../../docs/getting-started/installation.md). Use `bin/avsec` when `avsec`
   is not on the PATH, as
   [Put avsec on your PATH](../../../docs/getting-started/installation.md#put-avsec-on-your-path)
   describes.
2. Build the reduced copies as in
   [Check a reduced configuration](../../../docs/examples/README.md#check-a-reduced-configuration).
   Write the reduced segment file with the select-segments skill.
3. Find GPUs whose free memory covers the run with the `nvidia-smi` command in
   [settings](../../../docs/getting-started/installation.md#repository-and-compose-settings).
   Select them with the `--gpu` and `--nre-gpu` options in
   [Commands](../../../docs/reference/cli.md#commands). Leave `.env` unchanged unless the user
   asks for a change. Record the memory that the reduced run uses for the full run.
4. Use renderer and harmonizer ports that nobody else uses, with the options in
   [Automatic local services](../../../docs/reference/cli.md#automatic-local-services). A
   compatible service already running on a port is reused, whoever started it.
5. Print the planned commands with `avsec run COPY --dry-run` and the same options. This also
   loads the copy and its segment file, and stops when an image is missing. Then start
   `avsec run COPY` with those options.
6. Require exit code 0, which means no failed runs and no metric errors. See
   [Exit codes](../../../docs/reference/cli.md#exit-codes).
7. Stop the services that the run left running, as in
   [Stop the services](../../../docs/getting-started/quickstart.md#stop-the-services).
8. Keep the copies and the reduced segment file while their results are in use, because
   `avsec evaluate` reads them. Report them as untracked files. The tests of the supplied
   configurations load every YAML file in `configs/runs/` and `configs/selection/`, so remove the
   copies when the user no longer needs them.
9. Report the reduction and its result. A reduced run shows that the workflow runs, not the
   attack's impact.
