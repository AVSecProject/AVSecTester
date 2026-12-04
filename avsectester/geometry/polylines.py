"""Dimension-independent projection onto polyline segments."""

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


__all__ = ["project_to_polyline"]
