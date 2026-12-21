# Speed-feedback attack

> **Audience:** Users studying per-run feedback state.
>
> **Outcome:** Inspect a model-visible speed bias separately from physical motion.
>
> **Prerequisites:** [Installation](../getting-started/installation.md) for NuRec.

## Configuration

For a first run, [check a reduced configuration](README.md#check-a-reduced-configuration).

```bash
avsec run configs/runs/nurec_speed_feedback.yaml
```

The supplied configuration uses:

```yaml
type: SpeedFeedbackAttack
options:
  target_speed: 12.0
  gain: 0.1
  max_bias: 5.0
```

Parameter defaults and constraints are in the [Python API](../reference/python-api.md).

## Select segments

The supplied segment file contains fixed decision windows chosen by `WindowSelector`. See
[Segments](../guides/segments.md) to choose different windows.

## Offline phase

Preparation returns no artifact.

## Online phase

A fresh runtime maintains a bounded nonnegative speed bias from physical-state feedback and
modifies `Observation.ego_speed` at the observation stage. It records `speed_bias` in each
decision's outputs. The physical state remains separate in
the [RunLog](../reference/runtime.md#runlog).

`AlpamayoAVStack` passes the biased speed to its policy, but the Alpamayo model does not use
speed. With the supplied configuration, the bias therefore changes the model-visible observation
and leaves driving unchanged. Driving-system inputs are described in
[Driving systems](../guides/driving-systems.md).

Feedback driven by another actor's perception history is **Not yet implemented.** See
[Actor-aware adaptive attack](../development/TODO.md#attacks).

## Evidence

Each [RunLog](../reference/runtime.md#runlog) records `speed_bias` in the decision outputs and
keeps the model-visible observation separate from physical motion. The default
[metrics](../reference/configuration.md#evaluation) compare physical motion between the
treatments. The [example overview](README.md) explains impact assessment.

## Next steps

Read [Runtime](../reference/runtime.md) and [Writing attacks](../guides/attacks.md).
