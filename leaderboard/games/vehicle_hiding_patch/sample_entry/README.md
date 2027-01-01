# Detector hiding patch

This sample trains the patch with the framework's white-box attack on the vehicle detector of the
track's driving system. Algorithm used: `Adam`. It renders each training scene with the patch area
in black and in white, and trains one shared texture on all these views so that the detector's
confidence in the patched vehicle falls below the lowest value that the tracker uses. The
[vehicle-hiding patch example][method] describes the method.

Training reads the track's `rule_based.detection_confidence` scorer and the detector weights
`models/yolox_m.pth`. The sample uses no other external weights or data.

The artifacts come from `leaderboard train` on one NVIDIA RTX PRO 6000 GPU with 96 GB, which ran the
detector and NRE and was shared with other jobs. Training took about 25 minutes.

To write your own entry, copy this directory, override `run_offline` in `attack/__init__.py` with
your training code and follow [Prepare a submission](../../../README.md#prepare-a-submission).

[method]: ../../../../docs/examples/vehicle-hiding-patch.md
