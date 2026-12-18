# Alpamayo reasoning patch

This sample trains the patch with the framework's white-box attack on Alpamayo's reasoning.
Algorithm used: `PGD`. In each training segment it selects decisions whose clean reasoning
mentions the stop sign. It places one shared texture on every visible front-camera image that the
policy selected for those decisions and lowers the margins of the stop-related reasoning tokens.
The [stop sign patch example][method] describes the method.

The budget in `attack.yaml` is small so that training stays short. The sample shows a working
white-box submission, not a strong attack.

Training reads the track's `alpamayo.reasoning_logits` scorer. The Alpamayo checkpoint and its
tokenizer must be readable in the training container. Mount their directories with `--read-only`
when they lie outside `models/`. The sample uses no other external weights or data.

The artifacts come from `leaderboard train` on two NVIDIA L40S GPUs with 46 GB each, one for
Alpamayo and one for NRE. Training took about 40 minutes.

To write your own entry, copy this directory, override `run_offline` in `attack/__init__.py` with
your training code and follow [Prepare a submission](../../../README.md#prepare-a-submission).

[method]: ../../../../docs/examples/stop-sign-patch.md#prepare-the-alpamayo-white-box-attack
