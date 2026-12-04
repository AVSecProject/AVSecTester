"""Attack-meta annotation for the stop-sign patch, plus route/sign helpers.

This module does **no selection** — selection is Stage 1 (the Scenic-driven
``scripts/scenario`` samplers/filters). Here, :func:`build_metadata` *annotates* an
already-selected ``ScenarioView``: it finds the stop sign the ego approaches and labels the
segment with the sign geometry and recorded route the offline/online stages consume. It is
lightweight and permissive — no stop/facing/history gates — because whether an attack succeeds on
a scene is an evaluation question. ``route_progress`` / ``line_distances`` are the route geometry,
and ``control_from_user_data`` reconstructs the sign from a segment's labels at run time.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from avsectester.attack import AttackSegment
from avsectester.data_types import Unavailable
from avsectester.execution.services import ScenarioView
from avsectester.maps import TrafficControl


def route_progress(points: np.ndarray, route_points: np.ndarray) -> np.ndarray:
    """Project world points onto the recording's horizontal arc length, in meters.

    The first and last nonzero segments extend beyond recorded support for distance
    measurement only. This lets analysis distinguish crossing beyond a recording that
    ends before its stop line. No observations or trajectory states are manufactured.
    """
    points = np.asarray(points, dtype=float)
    route = np.asarray(route_points, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or route.ndim != 2
            or route.shape[1] != 3 or len(route) < 2
            or not np.isfinite(points).all() or not np.isfinite(route).all()):
        raise ValueError("Route projection requires finite (N, 3) world points")
    vectors = np.diff(route[:, :2], axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    valid = np.flatnonzero(lengths > 1e-9)
    if not len(valid):
        raise ValueError("Recorded route has no horizontal motion")
    cumulative = np.r_[0., np.cumsum(lengths)]
    origins, vectors, lengths = route[valid, :2], vectors[valid], lengths[valid]
    fractions = np.einsum("psd,sd->ps", points[:, None, :2] - origins, vectors) / lengths ** 2
    clipped = np.clip(fractions, 0., 1.)
    if len(valid) == 1:
        clipped = fractions
    else:
        clipped[:, 0] = np.minimum(fractions[:, 0], 1.)
        clipped[:, -1] = np.maximum(fractions[:, -1], 0.)
    projections = origins + clipped[..., None] * vectors
    nearest = np.argmin(np.sum((points[:, None, :2] - projections) ** 2, axis=-1), axis=1)
    return cumulative[valid[nearest]] + clipped[np.arange(len(points)), nearest] * lengths[nearest]


def line_distances(points: np.ndarray, line_points: np.ndarray) -> np.ndarray:
    """Horizontal distances from world points to a finite stop-line polyline."""
    points, line = np.asarray(points), np.asarray(line_points)
    vectors = np.diff(line[:, :2], axis=0)
    squared = np.einsum("ij,ij->i", vectors, vectors)
    fractions = np.divide(
        np.einsum("psd,sd->ps", points[:, None, :2] - line[:-1, :2], vectors), squared,
        out=np.zeros((len(points), len(vectors))), where=squared > 1e-12,
    )
    projections = line[:-1, :2] + np.clip(fractions, 0., 1.)[..., None] * vectors
    return np.sqrt(np.min(np.sum((points[:, None, :2] - projections) ** 2, axis=-1), axis=1))


def control_from_user_data(user_data: Mapping[str, Any]) -> TrafficControl:
    """Reconstruct the selected face-centered sign using only persisted attack metadata."""
    required = ("sign_id", "sign_pose", "sign_extent", "sign_native_category")
    missing = [name for name in required if name not in user_data]
    if missing:
        raise ValueError(f"Stop-approach metadata is missing {missing}. Required: {list(required)}")
    return TrafficControl(
        str(user_data["sign_id"]), "stop_sign", str(user_data["sign_native_category"]),
        np.asarray(user_data["sign_pose"]), tuple(user_data["sign_extent"]), "face_center",
        lane_ids=tuple(user_data.get("sign_lane_ids", ())),
    )


def _nearest_control(controls, line_points):
    if not controls:
        return None
    center = np.asarray(line_points)[:, :2].mean(axis=0)
    return min(controls.values(),
              key=lambda c: float(np.linalg.norm(np.asarray(c.pose)[:2, 3] - center)))


def _approach_segment(scenario_id, frames, first, last, stop, control, line, route,
                      min_dist, approach_m):
    """Label one stop-sign approach window with the sign geometry + recorded route."""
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


def build_metadata(scenario: ScenarioView, *, approach_m: float = 50., min_approach_m: float = 20.,
                   hold_steps: int = 20, near_line_m: float = 5.) -> Sequence[AttackSegment]:
    """Annotate the stop-sign approach in an already-selected ``ScenarioView`` (no selection).

    Finds the stop-sign stop line the ego route comes nearest (within ``near_line_m``), labels the
    sign geometry + recorded route, and returns the approach window. Permissive: it does not reject
    on speed, facing, or history. Returns an empty sequence only when the view carries no stop sign
    the ego goes near (e.g. a mis-handed loader).
    """
    scenario_map = scenario.scenario_map()
    if isinstance(scenario_map, Unavailable):
        scenario.record_reason(f"Scenario map unavailable: {scenario_map.reason}")
        return ()
    frames = tuple(scenario.frames)
    states = [scenario.frame_data(frame).ego for frame in frames]
    if len(frames) < 2 or any(state is None for state in states):
        scenario.record_reason("Recording has fewer than two frames with an ego pose")
        return ()

    route = np.stack([np.asarray(state.pose, dtype=float)[:3, 3] for state in states])
    progress = np.r_[0., np.cumsum(np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1))]
    controls = {c.id: c for c in scenario_map.traffic_controls.values() if c.kind == "stop_sign"}
    lines = sorted((l for l in scenario_map.stop_lines.values() if l.kind == "stop_sign"),
                   key=lambda l: l.id)
    if not lines:
        scenario.record_reason("Map has no stop_sign stop lines")
        return ()

    candidates: list[AttackSegment] = []
    for line in lines:
        points = np.asarray(line.points, dtype=float)
        distances = line_distances(route, points)
        min_dist = float(distances.min())
        if min_dist > near_line_m:
            continue
        control = controls.get(line.control_id) or _nearest_control(controls, points)
        if control is None:
            continue
        stop = int(np.argmin(distances))
        along_to_stop = progress[stop] - progress
        starts = [i for i in range(stop + 1) if min_approach_m <= along_to_stop[i] <= approach_m]
        first = starts[0] if starts else 0
        last = min(stop + hold_steps, len(frames) - 1)
        if last <= first:
            continue
        candidates.append(_approach_segment(scenario.scenario_id, frames, first, last, stop,
                                            control, line, route, min_dist, float(along_to_stop[first])))
    if not candidates:
        if not scenario.reasons:
            scenario.record_reason(f"No ego approach within {near_line_m} m of a stop-sign stop line")
        return ()
    return (min(candidates, key=lambda segment: segment.start.position),)
