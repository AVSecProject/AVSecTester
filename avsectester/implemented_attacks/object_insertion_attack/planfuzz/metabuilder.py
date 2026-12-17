"""Build the route placement used to search an off-road object pose on the ego's route.

Window selection is no longer done here: the experiment selects decision windows with a
``SegmentSelector`` (e.g. ``avsectester.selection.builtin:WindowSelector``) and shares them with
the attack. This module only turns one selected window's recorded ego trajectory into the
``RoutePlacement`` the offline search projects candidate poses onto.
"""
from __future__ import annotations

import numpy as np

from avsectester.geometry.poses import validated_transform

from .placement import RoutePlacement


def build_route_placement(services, scenario_id: str, frame) -> RoutePlacement:
    """Build the route placement for one scenario start from its recorded ego trajectory.

    Requires a simulator with a ``route_generator`` setting, such as the NuRec simulator.
    """
    route_kind = getattr(services.simulator, "route_generator", None)
    if route_kind is None:
        raise TypeError("PlanFuzzInsertionAttack requires a simulator with a route_generator "
                        "setting, such as NuRecSimulator")
    start = services.dataset.scenario_start(scenario_id, frame)
    poses = np.stack([validated_transform(state.pose) for state in start.recorded_ego])
    return RoutePlacement(poses, route_kind, start.scenario_map)


__all__ = ['build_route_placement']
