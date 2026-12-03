"""Metadata helpers for the stop-sign patch: route geometry and sign reconstruction.

Selection no longer lives here. Scene selection is a standalone, scenario-owned step
(:mod:`avsectester.scenario.stop_sign_approach`, driven by the Scenic description); this module
keeps only what the attack needs at validate/run time: route arc-length projection, stop-line
distances, and reconstructing the target sign from the persisted segment labels.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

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
