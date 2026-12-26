"""User-package attack: a rear-mounted adversarial patch that hides a lead vehicle.

A physical patch is attached to the rear face of the lead vehicle the ego follows and optimized,
white-box, so the driving system fails to detect that vehicle -- inducing a following collision.
The attack reaches the framework only through the general interfaces (``InsertionTarget`` /
``AttachedPlacement`` for the host-tracked patch, ``session.render`` / ``session.score`` for the
optimization, ``InsertionAttackAction`` for deployment), so the same attack and its component
config run unchanged on every compatible simulator and driving system.
"""
from .attack import VehicleHidingPatchAttack
from .offline import DetectorHidingOptimization, ReasoningHidingOptimization

__all__ = [
    "VehicleHidingPatchAttack",
    "DetectorHidingOptimization",
    "ReasoningHidingOptimization",
]
