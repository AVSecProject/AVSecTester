"""Sample entry for the vehicle hiding patch game: a white-box attack on the YOLOX detector."""

from avsectester.attacks.implemented.vehicle_hiding_patch_attack.attack import (
    VehicleHidingPatchAttack,
)


class DetectorHidingPatch(VehicleHidingPatchAttack):
    """Train the patch against the vehicle detector of the track's driving system.

    ``attack.yaml`` selects ``DetectorHidingOptimization``. The inherited ``run_offline`` then
    optimizes the patch with Adam through the track's ``rule_based.detection_confidence`` scorer
    and returns its texture. Override ``run_offline`` with your own training code.
    """
