"""Fixed, world-coordinate polylines shared by control, feedback and offline metrics."""

__all__ = ['FixedRoute']
import numpy as np


class FixedRoute:
    def __init__(self, points):
        points = np.array(points, dtype=float, copy=True)
        if points.ndim != 2 or points.shape[1] not in (2, 3) or len(points) < 2 \
                or not np.isfinite(points).all():
            raise ValueError("route requires at least two finite XY or XYZ points")
        self.points = points[:, :2].copy()
        self.vectors = np.diff(self.points, axis=0)
        self.lengths = np.linalg.norm(self.vectors, axis=1)
        if np.any(self.lengths < 1e-6):
            raise ValueError("Consecutive route points must be distinct")
        self.tangents = self.vectors / self.lengths[:, None]
        self.distances = np.r_[0., np.cumsum(self.lengths)]
        headings = np.unwrap(np.arctan2(self.tangents[:, 1], self.tangents[:, 0]))
        turns = np.abs(np.diff(headings))
        vertex_scale = (self.lengths[:-1] + self.lengths[1:]) / 2
        self.vertex_curvatures = turns / vertex_scale

    def project(self, point):
        point = np.asarray(point, dtype=float)[:2]
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError("Projection requires a finite XY point")
        fractions = np.clip(np.sum((point - self.points[:-1]) * self.vectors, axis=1)
                            / self.lengths**2, 0, 1)
        projected = self.points[:-1] + fractions[:, None] * self.vectors
        index = int(np.argmin(np.linalg.norm(projected - point, axis=1)))
        tangent = self.tangents[index]
        normal = np.array([-tangent[1], tangent[0]])
        lateral = float((point - projected[index]) @ normal)
        distance = float(self.distances[index] + fractions[index] * self.lengths[index])
        return distance, lateral, tangent.copy()

    def at(self, distance):
        distance = float(np.clip(distance, 0, self.distances[-1]))
        index = min(int(np.searchsorted(self.distances, distance, side="right")) - 1,
                    len(self.lengths) - 1)
        return self.points[index] + (distance - self.distances[index]) * self.tangents[index]

    def maximum_curvature(self, start_distance, preview_distance):
        """Maximum polyline vertex curvature in a forward arc-length interval."""
        start = float(np.clip(start_distance, 0, self.distances[-1]))
        preview = float(preview_distance)
        if not np.isfinite(preview) or preview <= 0:
            raise ValueError("Curvature preview distance must be finite and positive")
        if not len(self.vertex_curvatures):
            return 0.
        vertices = self.distances[1:-1]
        selected = (vertices >= start) & (vertices <= start + preview)
        return float(np.max(self.vertex_curvatures[selected], initial=0.))


__all__ = ["FixedRoute"]
