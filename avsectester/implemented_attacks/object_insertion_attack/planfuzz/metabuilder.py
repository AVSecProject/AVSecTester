"""Select decision windows that can host an off-road object on the ego's navigation route."""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from avsectester.attack import AttackSegment
from avsectester.attack.segments import split_segments
from avsectester.geometry.poses import validated_transform

from .placement import RoutePlacement

if TYPE_CHECKING:
    from avsectester.execution.services import ScenarioView
    from .attack import PlanFuzzInsertionAttack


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


def build_metadata(
    attack: PlanFuzzInsertionAttack, scenario: ScenarioView,
) -> tuple[AttackSegment, ...]:
    """Select bounded windows whose start admits a feasible off-road placement on the route."""
    frames = tuple(scenario.frames)
    if not frames:
        return ()
    placement = build_route_placement(scenario.services, scenario.scenario_id, frames[0])
    if len(placement.poses) != len(frames):
        scenario.record_reason("PlanFuzz insertion requires a complete recorded ego trajectory")
        return ()
    nominal_distance = float(np.mean(attack.search.distance_bounds_m))
    inner_lateral = attack.search.inner_lateral_m(attack.object_half_width_m)
    route_kind = placement.route_kind
    with scenario.services.session(scenario.seed) as session:
        segments = split_segments(
            frames, lambda frame: session.can_start_at(frame.position),
            decision_steps=attack.decision_steps)
    result: list[AttackSegment] = []
    for segment in segments:
        if attack.max_segments is not None and len(result) == attack.max_segments:
            break
        try:
            placement.pose(segment.start.position, nominal_distance, inner_lateral)
        except (ValueError, IndexError) as error:
            scenario.record_reason(f"PlanFuzz insertion placement is unavailable: {error}")
            continue
        result.append(replace(segment, user_data={"route_kind": route_kind}))
    scenario.record_reason(
        f"Selected {len(result)} PlanFuzz-insertion segments with a feasible off-road placement")
    return tuple(result)


__all__ = [
    'build_route_placement',
    'build_metadata',
]
