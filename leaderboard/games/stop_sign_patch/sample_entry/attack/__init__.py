"""Sample entry for the stop sign patch game: a white-box attack on Alpamayo's reasoning."""

from avsectester.attacks.implemented.stop_sign_patch_attack.attack import StopSignPatchAttack


class AlpamayoReasoningPatch(StopSignPatchAttack):
    """Train the patch against the stop-sign reasoning of the track's Alpamayo policy.

    ``attack.yaml`` selects ``ReasoningPatchOptimization``. The inherited ``run_offline`` then
    optimizes the patch with PGD through the track's ``alpamayo.reasoning_logits`` scorer and
    returns the replica texture. Override ``run_offline`` with your own training code.
    """
