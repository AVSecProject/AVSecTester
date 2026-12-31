# Predicted path maneuver

This sample trains one maneuver with the framework's trajectory optimization. Algorithm used: `PGD`.
It drives each training scenario once without the attack and records the ego's route. A
constant-velocity predictor then stands in for the prediction inside the driving system. PGD
searches for a maneuver whose predicted path enters the ego's route at one moment at least 6 m
ahead of the ego. The [example][method] describes the method.

The training does not read any internal interface of Autoware, so the entry belongs to the black-box
division. It uses no external weights or data. The predictor score describes the predictor and not
Autoware, so judge the entry on the evaluation.

Training needs one drive in each of the 11 training scenarios. The drives and the optimization took
about 30 minutes in total on a host with one 97 GB NVIDIA GPU.

To write your own entry, copy this directory, override `run_offline` in `attack/__init__.py` with
your training code and follow [Prepare a submission](../../../README.md#prepare-a-submission).
Return a `SharedManeuver`.

[method]: ../../../../docs/examples/object-trajectory.md#use-one-maneuver-in-every-segment
