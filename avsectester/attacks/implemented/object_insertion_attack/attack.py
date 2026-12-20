"""Connect object assets with online image insertion."""
from __future__ import annotations

from avsectester.attacks.attack import Attack
from avsectester.attacks.insertion import Insertion
from avsectester.attacks.insertion.compositor import PatchCompositor
from avsectester.attacks.insertion.placement import InsertionTarget, orientation_from_spec
from .assets import SignAsset
from .online import ObjectInsertionAttackRuntime


class ObjectInsertionAttack(Attack):
    """Composite a placed sign, person poster or traffic-light asset in one camera.

    The segment target supplies world or actor-local placement.
    """

    target_type = InsertionTarget

    def __init__(self, *, assets=None, orientation=None, sensor="front", compositor=None):
        self.assets = SignAsset() if assets is None else assets
        if not callable(getattr(self.assets, "planes", None)):
            raise TypeError("assets must be a planar asset object configured with type and options")
        self.orientation = orientation_from_spec(orientation)
        self.sensor = sensor
        if not isinstance(sensor, str) or not sensor:
            raise ValueError("sensor must be a nonempty declared sensor name")
        if compositor is not None and not isinstance(compositor, PatchCompositor):
            raise TypeError("compositor must be PatchCompositor or None")
        self.compositor = compositor

    def run_offline(self, context):
        return self.assets

    def create_runtime(self, segment, artifacts, scenario_map):
        if not isinstance(segment.target, InsertionTarget):
            raise ValueError("ObjectInsertionAttack requires an InsertionTarget")
        if artifacts is None:
            raise ValueError("ObjectInsertionAttack requires explicit artifacts")
        insertion = Insertion("object", artifacts, segment.target.placement, self.orientation)
        return ObjectInsertionAttackRuntime(self.sensor, insertion, self.compositor)


__all__ = [
    'ObjectInsertionAttack',
]
