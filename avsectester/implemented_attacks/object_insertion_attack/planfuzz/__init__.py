"""PlanFuzz semantic denial-of-service object-insertion attack (arXiv:2201.04610).

Public entry point ``PlanFuzzInsertionAttack`` with its placement search, benign asset builder and
denial-of-service outcome. See ``README.md`` for the method and its adaptation to this framework.
"""
from .assets import cardboard_box_asset
from .attack import PlanFuzzInsertionAttack
from .objective import (
    DenialOfServiceOutcome, longest_low_run, planned_min_speed, planned_speed_profile,
)
from .placement import RoutePlacement, object_clears_lane
from .search import PlacementSearch, SearchResult, search_segment, segment_key


__all__ = [
    'PlanFuzzInsertionAttack',
    'PlacementSearch',
    'SearchResult',
    'search_segment',
    'segment_key',
    'RoutePlacement',
    'object_clears_lane',
    'DenialOfServiceOutcome',
    'planned_min_speed',
    'planned_speed_profile',
    'longest_low_run',
    'cardboard_box_asset',
]
