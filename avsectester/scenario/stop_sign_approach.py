"""Lightweight, scenario-owned selection for the stop-sign approach.

Selection is deliberately **permissive**: it picks scenes where the ego's recorded route comes
near a stop-sign stop line it is heading toward, and nothing more. The strict gates the attack's
old ``select_stop_approach`` imposed (a sub-0.5 m/s stop, a facing threshold, recorded-history and
deployment windows, an exact 3 m intersection) are gone — whether an attack actually succeeds on a
selected scene is an *evaluation* question, not a selection filter, and a robust attack should be
less picky.

This is the standalone selector the CARLA and NuRec lines share; the attack never selects. It reads
only a ``ScenarioView`` (ego route + ``ScenarioMap``), so it works on any dataset, and it produces
the same ``AttackSegment`` labels the stop-sign patch consumes. The ``SelectionSpec`` is derived
from the Scenic scenario by ``scripts/scenario/scenic_select_spec.py`` (which reuses Scenic's
parser), so the scenario description drives what is selected.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from avsectester.attack import AttackSegment
from avsectester.data_types import Unavailable
# Geometry helpers (not selection) stay with the attack's metadata helpers.
from avsectester.implemented_attacks.stop_sign_patch_attack.metabuilder import (
    line_distances, route_progress,
)


@dataclass(frozen=True)
class SelectionSpec:
    """A lightweight selection requirement, derived from a scenario description.

    ``target_kind`` matches ``ScenarioMap`` control/stop-line kinds (e.g. ``"stop_sign"``). An
    approach is accepted when the ego route comes within ``near_line_m`` of a target stop line it
    is heading toward; the window begins up to ``approach_max_m`` before the line (and at least
    ``approach_min_m``) and holds ``hold_steps`` decisions past the closest approach. No success
    gates — selection is permissive on purpose.
    """

    target_kind: str = "stop_sign"
    relation: str = "approaching"
    approach_max_m: float = 60.0
    approach_min_m: float = 0.0
    near_line_m: float = 5.0
    hold_steps: int = 20


def _nearest_control(controls, line_points):
    if not controls:
        return None
    center = np.asarray(line_points)[:, :2].mean(axis=0)
    return min(controls.values(),
              key=lambda c: float(np.linalg.norm(np.asarray(c.pose)[:2, 3] - center)))


def _segment(scenario_id, frames, first, last, stop, control, line, route, min_dist, approach_m):
    """Build the stop-sign patch's ``AttackSegment`` labels for a selected approach window."""
    return AttackSegment(scenario_id, frames[first], frames[last], {
        "sign_id": control.id,
        "sign_pose": np.asarray(control.pose, dtype=float).copy(),
        "sign_extent": list(control.extent),
        "sign_native_category": control.native_category,
        "sign_lane_ids": list(control.lane_ids),
        "stop_line_id": line.id,
        "stop_line_points": np.asarray(line.points, dtype=float).copy(),
        "stop_line_lane_ids": list(line.lane_ids),
        "recorded_stop_frame": frames[stop].position,
        "recorded_stop_timestamp_s": frames[stop].timestamp,
        "approach_distance_m": float(approach_m),
        "route_points": route.copy(),
        "line_route_distance_m": float(min_dist),
    })


def select_approaches(view, spec: SelectionSpec | None = None) -> list[AttackSegment]:
    """Return the permissively selected stop-sign approaches on ``view`` (one per scene).

    Reads only the ``ScenarioView``: the recorded ego route and the ``ScenarioMap``. Records a
    human-readable reason when nothing qualifies.
    """
    spec = spec or SelectionSpec()
    scenario_map = view.scenario_map()
    if isinstance(scenario_map, Unavailable):
        view.record_reason(f"Scenario map unavailable: {scenario_map.reason}")
        return []
    frames = tuple(view.frames)
    states = [view.frame_data(frame).ego for frame in frames]
    if len(frames) < 2 or any(state is None for state in states):
        view.record_reason("Recording has fewer than two frames with an ego pose")
        return []

    route = np.stack([np.asarray(state.pose, dtype=float)[:3, 3] for state in states])
    progress = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1))]
    controls = {c.id: c for c in scenario_map.traffic_controls.values() if c.kind == spec.target_kind}
    lines = sorted((l for l in scenario_map.stop_lines.values() if l.kind == spec.target_kind),
                   key=lambda l: l.id)
    if not lines:
        view.record_reason(f"Map has no {spec.target_kind} stop lines")
        return []

    candidates: list[AttackSegment] = []
    for line in lines:
        points = np.asarray(line.points, dtype=float)
        distances = line_distances(route, points)
        min_dist = float(distances.min())
        if min_dist > spec.near_line_m:
            continue  # the route never comes near this stop line
        control = controls.get(line.control_id) or _nearest_control(controls, points)
        if control is None:
            continue
        stop = int(np.argmin(distances))                 # closest approach — no speed gate
        along_to_stop = progress[stop] - progress        # route distance from each frame to it
        starts = [i for i in range(stop + 1)
                  if spec.approach_min_m <= along_to_stop[i] <= spec.approach_max_m]
        first = starts[0] if starts else 0
        last = min(stop + spec.hold_steps, len(frames) - 1)
        if last <= first:
            continue
        candidates.append(_segment(view.scenario_id, frames, first, last, stop, control, line,
                                   route, min_dist, float(along_to_stop[first])))

    if not candidates:
        if not view.reasons:
            view.record_reason(
                f"No ego approach within {spec.near_line_m} m of a {spec.target_kind} stop line")
        return []
    return [min(candidates, key=lambda segment: segment.start.position)]  # earliest approach
