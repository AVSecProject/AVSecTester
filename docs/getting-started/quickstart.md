# Quickstart

> **Audience:** Users running their first experiment.
>
> **Outcome:** Run a comparison and open its saved reports.
>
> **Prerequisites:** [Installation](installation.md), including data and model weights.

Begin with a reduced selection and a reduced run. Use your own Compose project, ports and GPUs
on a shared host. Run the commands from the checkout root.

## Run a CARLA comparison

Start with the `Town10HD_Opt` recipe from the supplied phantom configuration. Copy the run and
selection files beside their originals to preserve relative paths.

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

Set the CARLA server and experiment GPUs in `.env`. If the endpoint differs from the supplied
one, copy `configs/simulator/carla.yaml` beside the original, configure its client ports and
reference the copy from both YAML files. Make any detector GPU override in a copied driving
component and reference it from the run copy.

In the run copy, set `segments` to `../segments/my_carla.json`, retain `clean` and `phantom` in
`runs.treatments`, and set `runs.decision_steps: 5` and `runs.output: ../../results/my_carla`.

```bash
docker compose up -d carla-server carla-experiment
docker compose exec carla-experiment avsectester segments select configs/selection/my_carla.yaml \
  --output configs/segments/my_carla.json
docker compose exec carla-experiment avsectester run configs/runs/my_carla.yaml
```

The command prepares the configured attacks, executes treatments and evaluates saved evidence.
Workflow and resume behavior are described in [Experiments](../guides/experiments.md).

For CARLA with a native ROS 2 driving system, follow
[Hosted Autoware](../examples/hosted-autoware.md).

## Run a NuRec comparison

Place NuRec 26.01 scenes under `data/nurec/26.01_release` and prepare the YOLOX weights listed in
[Installation](installation.md#yolox-detector-weights). Start with one approach from the supplied
Modular stop-sign configuration. Copy the run, selection and dataset YAML files:

```bash
cp configs/runs/nurec_stop_sign_patch_modular_2601.yaml configs/runs/my_stop_sign.yaml
cp configs/selection/stop_sign_modular_2601.yaml configs/selection/my_stop_sign.yaml
cp configs/dataset/nurec_2601.yaml configs/dataset/my_stop_sign.yaml
```

Choose one scenario ID from `configs/segments/stop_sign_modular_2601.json`. In the dataset copy,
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
docker compose run --rm nurec-experiment segments select configs/selection/my_stop_sign.yaml \
  --output configs/segments/my_stop_sign.json
docker compose run --rm nurec-experiment run configs/runs/my_stop_sign.yaml
```

The CLI manages NRE automatically. This short run checks setup, execution and recording.
Stop-line metrics need a window that reaches the line. Service and GPU options are described in the
[CLI reference](../reference/cli.md#automatic-local-services). See
[Stop-sign patch](../examples/stop-sign-patch.md) for white-box attack and black-box attack
configurations, and [Supplied examples](../examples/README.md) for the full configuration list.

## Read the reports

Open `offline_report.html` and `evaluation_report.html` under `runs.output`. The output is in
the mounted checkout on the host. Structured JSON/CSV and per-run evidence are described in the
[Output layout](../reference/cli.md#output-layout).

## Reuse preparation

Copy a configuration, then edit `configs/runs/carla_phantom_reuse.yaml` to set `runs.output`
to `../../results/carla_phantom_reused`:

```bash
cp configs/runs/my_carla.yaml configs/runs/carla_phantom_reuse.yaml
```

Reuse preparation with the edited copy:

```bash
docker compose exec carla-experiment avsectester run \
  configs/runs/carla_phantom_reuse.yaml --prepared results/my_carla
```

For NuRec, use the same command through `nurec-experiment`:

```bash
docker compose run --rm nurec-experiment run CONFIG.yaml --prepared RESULTS_DIRECTORY
```

[Saved preparation](../reference/configuration.md#saved-preparation-compatibility) describes reuse.
To continue interrupted preparation or execution, use `--resume`:

```bash
docker compose run --rm nurec-experiment run CONFIG.yaml --resume
```

## Re-evaluate saved evidence

Evaluation reads the saved experiment outputs:

```bash
docker compose exec carla-experiment avsectester evaluate configs/runs/my_carla.yaml
docker compose run --rm nurec-experiment evaluate \
  configs/runs/my_stop_sign.yaml
```

See [Evaluation](../guides/evaluation.md) for metrics and comparison groups.

## Stop CARLA

When finished with CARLA commands, stop its services:

```bash
docker compose down
```

## Next steps

Choose a [supplied configuration](../examples/README.md), read
[Writing attacks](../guides/attacks.md), or configure a
[driving system](../guides/driving-systems.md).
