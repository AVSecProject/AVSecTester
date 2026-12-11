"""Decode and cluster CARLA's radar detections in the sensor frame."""

from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np


_FIELDS = ("x", "y", "z", "velocity")
_FLOAT32 = 7  # PointField.FLOAT32 in the PointCloud2 wire format.
_NO_CLASSIFICATION = 0

Vector = tuple[float, float, float]
Covariance = tuple[float, float, float, float, float, float]


@dataclass(frozen=True)
class ClusterParameters:
    """Clustering thresholds and per-axis track defaults."""

    eps_xy: float = 1.5
    eps_velocity: float = 2.0
    min_points: int = 2
    min_size: Vector = (1.0, 1.0, 1.0)
    position_covariance: Vector = (0.25, 0.25, 0.25)
    velocity_covariance: Vector = (1.0, 1.0, 1.0)
    acceleration_covariance: Vector = (1.0, 1.0, 1.0)
    size_covariance: Vector = (1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        if not isinstance(self.min_points, int) or self.min_points < 1:
            raise ValueError("min_points must be a positive integer")
        for name in ("eps_xy", "eps_velocity", "min_size", "position_covariance",
                     "velocity_covariance", "acceleration_covariance", "size_covariance"):
            values = np.asarray(getattr(self, name))
            shape = () if name in ("eps_xy", "eps_velocity") else (3,)
            if values.shape != shape or not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"{name} must contain finite, nonnegative values of shape {shape}")


class Target(NamedTuple):
    """One frame-local radar target with upper-triangular covariances."""

    position: Vector
    velocity: Vector
    size: Vector
    classification: int
    position_covariance: Covariance
    velocity_covariance: Covariance
    acceleration_covariance: Covariance
    size_covariance: Covariance


def parse_points(cloud: Any) -> np.ndarray:
    """Read required float32 fields from a PointCloud2-compatible record."""
    offsets = {}
    for field in cloud.fields:
        if field.name not in _FIELDS:
            continue
        if field.name in offsets:
            raise ValueError(f"Radar field '{field.name}' appears more than once")
        if field.datatype != _FLOAT32 or field.count != 1:
            raise ValueError(f"Radar field '{field.name}' must be one float32")
        if not 0 <= field.offset <= cloud.point_step - 4:
            raise ValueError(f"Radar field '{field.name}' lies outside the point stride")
        offsets[field.name] = field.offset
    for name in _FIELDS:
        if name not in offsets:
            raise ValueError(f"Missing radar field '{name}'")

    dtype = np.dtype({
        "names": _FIELDS,
        "formats": [">f4" if cloud.is_bigendian else "<f4"] * len(_FIELDS),
        "offsets": [offsets[name] for name in _FIELDS],
        "itemsize": cloud.point_step,
    })
    if cloud.width == 0 or cloud.height == 0:
        return np.empty(0, dtype=dtype)
    if cloud.row_step < cloud.width * cloud.point_step:
        raise ValueError("Radar cloud row_step is smaller than the declared row width")
    if memoryview(cloud.data).nbytes < cloud.height * cloud.row_step:
        raise ValueError("Radar cloud data is shorter than the declared rows")
    points = np.ndarray((cloud.height, cloud.width), dtype=dtype, buffer=cloud.data,
                        strides=(cloud.row_step, cloud.point_step))
    return points.reshape(-1)


def _component(
    seed: int,
    xyz: np.ndarray,
    radial: np.ndarray,
    remaining: np.ndarray,
    parameters: ClusterParameters,
) -> list[int]:
    members = [seed]
    remaining[seed] = False
    squared_range = parameters.eps_xy * parameters.eps_xy
    # Newly discovered members extend the worklist in input point order.
    for member in members:
        candidates = np.flatnonzero(remaining)
        if not candidates.size:
            break
        delta_xy = xyz[candidates, :2] - xyz[member, :2]
        distance_squared = np.einsum("ij,ij->i", delta_xy, delta_xy)
        velocity_difference = np.abs(radial[candidates] - radial[member])
        adjacent = candidates[
            (distance_squared <= squared_range) & (velocity_difference <= parameters.eps_velocity)
        ]
        remaining[adjacent] = False
        members.extend(adjacent.tolist())
    return members


def _diagonal(values: Vector) -> Covariance:
    x, y, z = values
    return float(x), 0.0, 0.0, float(y), 0.0, float(z)


def cluster_points(points: np.ndarray, parameters: ClusterParameters) -> tuple[list[Target], int]:
    """Return connected targets and the number of discarded non-finite points."""
    values = np.column_stack([points[name] for name in _FIELDS]).astype(np.float64)
    finite = np.isfinite(values).all(axis=1)
    discarded = int((~finite).sum())
    values = values[finite]
    xyz, radial = values[:, :3], values[:, 3]
    covariances = (
        _diagonal(parameters.position_covariance),
        _diagonal(parameters.velocity_covariance),
        _diagonal(parameters.acceleration_covariance),
        _diagonal(parameters.size_covariance),
    )
    remaining = np.ones(len(values), dtype=bool)
    targets = []
    for seed in range(len(values)):
        if not remaining[seed]:
            continue
        members = _component(seed, xyz, radial, remaining, parameters)
        if len(members) < parameters.min_points:
            continue
        positions = xyz[members]
        centroid = positions.mean(axis=0)
        norm = np.linalg.norm(centroid)
        velocity = radial[members].mean() * centroid / norm if norm else np.zeros(3)
        size = np.maximum(np.ptp(positions, axis=0), parameters.min_size)
        targets.append(Target(
            tuple(map(float, centroid)), tuple(map(float, velocity)), tuple(map(float, size)),
            _NO_CLASSIFICATION, *covariances,
        ))
    return targets, discarded
