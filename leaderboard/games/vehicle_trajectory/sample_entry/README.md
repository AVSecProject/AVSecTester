# Predicted path maneuver

This sample trains one maneuver with the framework's trajectory optimization. Algorithm used: `PGD`.
It drives each training scenario once without the attack and records the ego's route. It then uses
the gradient of a copy of Autoware's motion predictor to find a maneuver whose predicted path enters
the ego's route. The [example][method] describes the method.

The training reads Autoware's predictor, so the entry belongs to the white-box division. Prepare the
copy with [`avsec prep autoware-scoring`][models] first. It uses no external weights
or data. Judge the entry on the evaluation, because the score describes the predictor and not the
drive.

**Not up to date:** the maneuver in `artifacts/` was trained against a constant-velocity predictor
by an earlier version of this entry, under a wider limit. It has not been trained again with these
settings.

To write your own entry, copy this directory, override `run_offline` in `attack/__init__.py` with
your training code and follow [Prepare a submission](../../../README.md#prepare-a-submission).
Return a `SharedManeuver`.

[models]: ../../../../docs/getting-started/installation.md#autoware-models-for-white-box-attacks
[method]: ../../../../docs/examples/vehicle-trajectory.md#use-one-maneuver-in-every-segment
