---
name: run-experiment
description: Run a full experiment from a supplied configuration and report its results.
---

# Run an experiment

A full run can occupy GPUs for hours. Start one only when the user asks for it.

## Steps

1. Start from the supplied configuration that fits the task, listed in
   [Configurations](../../../docs/examples/README.md#configurations). Copy it before any change.
   Keep the supplied settings unless the task requires a change, and record every change.
2. Check a reduced copy with the quick-run skill first. It also checks the installation.
3. Choose GPUs from the memory that the reduced run used, and choose service ports, as the
   quick-run skill does. Print the plan with `avsec run CONFIG --dry-run` and those options.
4. Start `avsec run CONFIG` with the same options in the background. Keep its console output in a
   log file outside `runs.output`, because a nonempty `runs.output` requires `--resume`. Never
   delete output that you did not create.
5. If the run stops early, continue it with `--resume`. See
   [Resume interrupted work](../../../docs/guides/experiments.md#resume-interrupted-work).
6. Check the exit code in [Exit codes](../../../docs/reference/cli.md#exit-codes). After a
   failure, read the error in the log and the run status in the evaluation report before
   changing anything.
7. Read the reports as
   [Read the reports](../../../docs/getting-started/quickstart.md#read-the-reports) describes.
   [Reports and statistics](../../../docs/guides/evaluation.md#reports-and-statistics) defines
   the summaries, paired differences and the noise floor. An unavailable value is missing
   evidence, not zero. Judge a difference against the run-to-run variation.
8. Before you report that an attack had no effect, confirm in the
   [run logs](../../../docs/reference/runtime.md#runlog) that its actions were applied and that
   the model-visible
   [records](../../../docs/reference/runtime.md#physical-and-model-visible-records) changed.
   Then check in [Driving systems](../../../docs/guides/driving-systems.md) whether the driving
   system uses the attacked input.
9. After changing only metric settings, recompute the reports with `avsec evaluate CONFIG`, as
   in [Re-evaluate](../../../docs/getting-started/quickstart.md#re-evaluate-saved-evidence).
10. Stop the services that the run left running, as in
    [Stop the services](../../../docs/getting-started/quickstart.md#stop-the-services).
11. Report the configuration, every change from the supplied settings, the numbers of completed
    and failed runs, and the per-treatment and paired results with their counts.
