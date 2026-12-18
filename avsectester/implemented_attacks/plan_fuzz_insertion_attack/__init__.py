"""PlanFuzz semantic denial-of-service object-insertion attack (arXiv:2201.04610).

The package exports only its ``Attack`` subclass, ``PlanFuzzInsertionAttack``. Option types used
from configurations stay public through their own modules: the placement search is
``plan_fuzz_insertion_attack.search:PlacementSearch`` and the benign default object is
``plan_fuzz_insertion_attack.assets:cardboard_box_asset``.
"""
from .attack import PlanFuzzInsertionAttack


__all__ = [
    'PlanFuzzInsertionAttack',
]
