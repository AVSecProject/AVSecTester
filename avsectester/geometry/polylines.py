"""Polyline projection and intersection in canonical coordinates."""

import numpy as np


def project_to_polyline(points: np.ndarray, point: np.ndarray) -> tuple[np.ndarray, int, float]:
    """Return the closest point, segment index and distance along a polyline.

    Pass a nonempty array of points and a query point in the same dimensions. The projection
    is clamped to the polyline endpoints. A single point returns index and distance zero.
    """
    if len(points) == 1:
        return points[0].copy(), 0, 0.0
    vectors = np.diff(points, axis=0)
    squared = np.einsum("ij,ij->i", vectors, vectors)
    fractions = np.divide(np.einsum("ij,ij->i", point - points[:-1], vectors), squared,
                          out=np.zeros_like(squared), where=squared > 0)
    fractions = np.clip(fractions, 0.0, 1.0)
    projections = points[:-1] + fractions[:, None] * vectors
    index = int(np.argmin(np.sum((projections - point) ** 2, axis=1)))
    lengths = np.sqrt(squared)
    distance = lengths[:index].sum() + fractions[index] * lengths[index]
    return projections[index], index, float(distance)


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


def route_crossing_distances(
    route: np.ndarray, line: np.ndarray, *, endpoint_tolerance_m: float = 3.,
) -> list[float]:
    """Return horizontal route distances at crossings of the given line.

    The first and last moving segments extend beyond the recorded route. Crossings
    at a line endpoint or within the given distance of it are considered.
    Distances are sorted and measured from the route origin in meters.
    """
    route, line = np.asarray(route, dtype=float), np.asarray(line, dtype=float)
    vectors = np.diff(route[:, :2], axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    valid = np.flatnonzero(lengths > 1e-9)
    cumulative = np.r_[0., np.cumsum(lengths)]
    distances = []
    for route_index in valid:
        vector = vectors[route_index]
        for first, second in zip(line[:-1, :2], line[1:, :2]):
            transverse = second - first
            determinant = vector[0] * transverse[1] - vector[1] * transverse[0]
            if abs(determinant) < 1e-9:
                continue
            offset = first - route[route_index, :2]
            fraction = (offset[0] * transverse[1] - offset[1] * transverse[0]) / determinant
            line_fraction = (offset[0] * vector[1] - offset[1] * vector[0]) / determinant
            endpoint_distance = abs(line_fraction - np.clip(line_fraction, 0., 1.)) * np.linalg.norm(transverse)
            if endpoint_distance >= endpoint_tolerance_m:
                continue
            in_support = -1e-8 <= fraction <= 1 + 1e-8
            before_support = route_index == valid[0] and fraction < 0
            after_support = route_index == valid[-1] and fraction > 1
            if in_support or before_support or after_support:
                distances.append(float(cumulative[route_index] + fraction * lengths[route_index]))
    return sorted(set(round(distance, 8) for distance in distances))


__all__ = ["project_to_polyline", "route_progress", "line_distances", "route_crossing_distances"]
