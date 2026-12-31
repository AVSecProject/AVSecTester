# Quickstart

> **Audience:** Users running their first experiment.
>
> **Outcome:** Run a comparison and open its saved reports.
>
> **Prerequisites:** [Installation](installation.md), including data and model weights.

Every experiment is driven by the `avsec` command. It reads a configuration from
`configs/runs/`, selects the right backend, starts any simulator or renderer that is needed, runs
the experiment and scores it. Pass a configuration by name (for example `my_carla`) or by path.

Each run configuration references a pre-selected [segment file](../guides/segments.md). The
supplied configurations ship with one, so you can `avsec run` them directly. Below you build your
own reduced selection and reduced run. Use your own Compose project, ports and GPUs on a shared
host.

## Run a CARLA comparison

Complete [Installation](installation.md), including the matching AdditionalMaps content pack, and
select available CARLA GPUs in the Compose settings. Start with the `Town10HD_Opt` recipe from the
supplied phantom configuration. Copy the run and selection files beside their originals so their
component references and relative paths still resolve (relative paths resolve from the file's
directory):

```bash
cp configs/runs/carla_phantom.yaml configs/runs/my_carla.yaml
cp configs/selection/carla_phantom.yaml configs/selection/my_carla.yaml
```

In the selection copy, set `selector.options.max_segments` to `1` and add:

```yaml
split:
  manual:
    test: [town10hd_lead]
```

Set the CARLA server and experiment GPUs in `.env`. Your machine's endpoint and GPU live in the
referenced component files, shared by every run configuration that uses them: set
`options.client.connect_ip` and `options.client.connect_port` in `configs/simulator/carla.yaml`
(copy it beside the original and reference the copy if your endpoint differs), and any detector
GPU override in a copied driving component referenced from the run copy. In the run copy, set
`segments` to `../segments/my_carla.json`, retain `clean` and `phantom` in `runs.treatments`, and
set `runs.decision_steps: 5` and `runs.output: ../../results/my_carla`.

Select the segment file once, then run:

```bash
avsec segments select my_carla --output configs/segments/my_carla.json
avsec run my_carla
```

`avsec run` starts the CARLA services the configuration needs, prepares the configured attacks,
executes the treatments and evaluates the results. Workflow and resume behavior are described in
[Experiments](../guides/experiments.md).

For CARLA with a native ROS 2 driving system, follow
[Hosted Autoware](../examples/hosted-autoware.md).

## Run a NuRec comparison

Place NuRec 26.01 scenes under `data/nurec/26.01_release` and prepare the YOLOX weights listed in
[Installation](installation.md#yolox-detector-weights). Start with one approach from the supplied
rule-based stop-sign configuration. Copy the run, selection and dataset YAML files:

```bash
cp configs/runs/nurec_stop_sign_patch_rule_based_2601.yaml configs/runs/my_stop_sign.yaml
cp configs/selection/stop_sign_rule_based_2601.yaml configs/selection/my_stop_sign.yaml
cp configs/dataset/nurec_2601.yaml configs/dataset/my_stop_sign.yaml
```

Choose one scenario ID from `configs/segments/stop_sign_rule_based_2601.json`. In the dataset copy,
replace `options.dataroot` with `options.usdz_paths` listing that scenario's archive. Reference
the dataset copy from both YAML files. In the selection copy, replace the random split with
`split.manual.test` listing the chosen ID.

In the run copy, set `segments: ../segments/my_stop_sign.json`. Keep the `clean` and `white`
treatments and their two entries under `attacks`. Set `runs.decision_steps: 5` and choose
`runs.output: ../../results/my_stop_sign`. Set `NUREC_GPU` in `.env`. The run's top-level `device`
selects the detector device inside the experiment container. If you need a different NRE port,
copy `configs/simulator/nurec_front_2601.yaml`, set `options.renderer.options.endpoint` and use
the copy in both YAML files.

```bash
avsec segments select my_stop_sign --output configs/segments/my_stop_sign.json
avsec run my_stop_sign
```

`avsec` starts and stops the NuRec renderer for you. This short run checks setup, execution and
recording. Stop-line metrics need a window that reaches the line. Service reuse and GPU options
are described in the [CLI reference](../reference/cli.md#services). See
[Stop-sign patch](../examples/stop-sign-patch.md) for the white-box and black-box attack
configurations, and [Supplied examples](../examples/README.md) for the full configuration list.

## Read the reports

Open `offline_report.html` and `evaluation_report.html` under `runs.output`, in your checkout on
the host. Structured JSON/CSV and per-run evidence are described in the
[Output layout](../reference/cli.md#output-layout).

To view the saved runs, render one GIF and one filmstrip per completed run, grouped by treatment:

```bash
avsec visualize my_stop_sign
```

This writes one GIF and one JPEG filmstrip per run into `run_animations/` under `runs.output`.

## Reuse preparation

Preparing attacks can be the slow part of a run. To reuse a completed preparation in a new
experiment, copy the configuration, set a new `runs.output`, and point `--prepared` at the
previous output:

```bash
cp configs/runs/my_carla.yaml configs/runs/my_carla_reuse.yaml
avsec run my_carla_reuse --prepared results/my_carla
```

[Saved preparation](../reference/configuration.md#saved-preparation-compatibility) describes the
reuse rules. To continue an interrupted preparation or run instead, use `--resume`:

```bash
avsec run my_stop_sign --resume
```

## Re-evaluate saved evidence

Evaluation reads the saved experiment outputs, so you can recompute metrics without re-running
anything. It needs no GPU and no simulator:

```bash
avsec evaluate my_carla
avsec evaluate my_stop_sign
```

See [Evaluation](../guides/evaluation.md) for metrics and comparison groups.

## Stop the services

`avsec run` leaves CARLA Compose services running for reuse. Its automatically started NRE and
traffic services stop when the run ends. If you used `avsec up` to keep NRE or traffic running,
pass the configuration to `avsec down` so it can stop those services too:

```bash
avsec down my_carla
```

## Next steps

Choose a [supplied configuration](../examples/README.md), read
[Writing attacks](../guides/attacks.md), or configure a
[driving system](../guides/driving-systems.md).
