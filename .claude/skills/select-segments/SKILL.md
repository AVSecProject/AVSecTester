---
name: select-segments
description: Write a new segment file for a run whose scenario windows no supplied file provides.
---

# Select scenario segments

A segment file fixes the scenario windows and targets that all treatments of a run share.
[Select scenario segments](../../../docs/guides/segments.md) explains selectors, splits and the
file format.

## Steps

1. Copy a supplied selection configuration in `configs/selection/`. Keep the copy beside the
   original so that its component references resolve. Edit the copy as the
   [selection reference](../../../docs/reference/configuration.md#selection-configuration)
   describes.
2. Write a new segment file with `avsec segments select`, as in
   [Segments](../../../docs/reference/cli.md#segments). Never overwrite a supplied segment file.
   Run it with `--dry-run` first, which stops when an image is missing.
3. A selector needs NuRec services or a running CARLA server when its
   `requires_simulator_services` is true. The API reference lists the value for the
   [general](../../../docs/reference/python-api.md#avsectesterselectionimplementedgeneral) and
   [stop-sign](../../../docs/reference/python-api.md#avsectesterselectionimplementedstop_sign)
   selectors. For such a selector, select a GPU whose free memory covers the job with `--gpu`.
4. Check the reported counts. Each part that the run uses needs at least one segment.
5. Set `segments` in a copy of the run configuration to the new file. Check that the copy loads
   with `avsec run COPY --dry-run`.
6. Report the new segment file with any results. Results on different segment files cover
   different scenarios.
