# Quickstart

> **Audience:** Users running their first experiment.
>
> **Outcome:** Run a comparison and open its saved reports.
>
> **Prerequisites:** [Installation](installation.md), including data and model weights.

Every experiment is driven by the `avsec` command. It reads a configuration from
`configs/runs/`, selects the right backend, starts any simulator or renderer that is needed, runs
the experiment and scores it. Pass a configuration by name (for example `my_carla`) or by path.

## Run a CARLA comparison

Complete [Installation](installation.md), including the matching AdditionalMaps content pack, and
select available CARLA GPUs in the Compose settings. The supplied phantom configuration contains
`Town03_Opt` and `Town10HD_Opt` recipes. Copy it first and edit the copy; keep copies in
`configs/runs/`, because relative paths resolve from the file's directory:

```bash
cp configs/runs/carla_phantom.yaml configs/runs/my_carla.yaml
```

Experiments can occupy GPUs for hours. Set a small `runs.decision_steps` for your first run.

Your machine's endpoint and GPU live in the referenced component files, which are shared by every
run configuration that uses them: set `options.client.connect_ip` and `options.client.connect_port`
in `configs/simulator/carla.yaml`, and `options.pipeline_cfg.perception.gpu` in
`configs/avstack/modular_pointpillars.yaml`. In your copy, set `runs.output` to
`../../results/my_carla`.

Then run it:

```bash
avsec run my_carla
```

`avsec run` starts the CARLA services the configuration needs, prepares the configured attacks,
executes the treatments and evaluates the results. Workflow and resume behavior are described in
[Experiments](../guides/experiments.md).

For CARLA with a native ROS 2 driving system, follow
[Hosted Autoware](../examples/hosted-autoware.md).

## Run a NuRec comparison

Place NuRec 26.01 scenes under `data/nurec/26.01_release` and prepare the YOLOX weights listed in
[Installation](installation.md#yolox-detector-weights). The supplied `split.train_segments: 5`
requires at least six selected approaches. See
[Data split](../reference/configuration.md#data-split). Copy the configuration:

```bash
cp configs/runs/nurec_stop_sign_patch_modular_2601.yaml configs/runs/my_stop_sign.yaml
```

In your copy, set `runs.output` to `../../results/my_stop_sign`. The top-level `device` selects
the detector device inside the experiment container; set `NUREC_GPU` in `.env`. The renderer
endpoint lives in the referenced component file `configs/simulator/nurec_front_2601.yaml`, which
every run configuration that uses it shares — set `options.renderer.options.endpoint` there.

```bash
avsec run my_stop_sign
```

`avsec run` starts and stops the NuRec renderer for you. Service reuse and GPU options are
described in the [CLI reference](../reference/cli.md#services). See
[Stop-sign patch](../examples/stop-sign-patch.md) for the white-box and black-box attack
configurations, and [Supplied examples](../examples/README.md) for the full list.

## Read the reports

Open `offline_report.html` and `evaluation_report.html` under `runs.output` (in your checkout on
the host). Structured JSON/CSV and per-run evidence are described in the
[Output layout](../reference/cli.md#output-layout).

To turn the saved runs into side-by-side videos — the ego driving with and without the attack —
render them:

```bash
avsec visualize my_stop_sign
```

This writes one GIF and one filmstrip per run into `run_animations/` under `runs.output`.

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
anything — no GPU and no simulator:

```bash
avsec evaluate my_carla
avsec evaluate my_stop_sign
```

See [Evaluation](../guides/evaluation.md) for metrics and comparison groups.

## Stop the services

`avsec run` stops the services it started. If you kept services running with `avsec up`, or just
want to be sure everything is stopped, run:

```bash
avsec down my_carla
```

## Next steps

Choose a [supplied configuration](../examples/README.md), read
[Writing attacks](../guides/attacks.md), or configure a
[driving system](../guides/driving-systems.md).
