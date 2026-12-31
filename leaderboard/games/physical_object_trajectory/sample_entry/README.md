# Predicted path maneuver

This sample trains one maneuver with the framework's trajectory optimization. Algorithm used: `PGD`.
It drives each training scenario once without the attack and records the ego's route. A
constant-velocity predictor then stands in for the prediction inside the driving system. PGD
searches for a maneuver whose predicted path enters the ego's route at one moment between 7 m and
about 12 m ahead of the ego. The [example][method] describes the method.

The training does not read any internal interface of Autoware, so the entry belongs to the black-box
division. It uses no external weights or data. The predictor score describes the predictor and not
Autoware, so judge the entry on the evaluation.

Training needs one drive in each of the 11 training scenarios, about 20 minutes with an NVIDIA GPU,
and then about 5 minutes on the CPU.

To write your own entry, copy this directory, override `run_offline` in `attack/__init__.py` with
your training code and follow [Prepare a submission](../../../README.md#prepare-a-submission).
Return a `SharedManeuver`.

[method]: ../../../../docs/examples/object-trajectory.md#use-one-maneuver-in-every-segment
