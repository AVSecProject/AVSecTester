"""Public ObjectInsertionAttack implementation and the PlanFuzz insertion attack."""
from .attack import ObjectInsertionAttack
from .planfuzz import PlanFuzzInsertionAttack


__all__ = [
    'ObjectInsertionAttack',
    'PlanFuzzInsertionAttack',
]
