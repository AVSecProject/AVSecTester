"""First-hit triangle ray casting from a single origin, in pure NumPy.

Used to turn a :class:`~avsec_user_attacks.beam_model.BeamGrid` into the points a LiDAR would
actually report off a phantom mesh. Taking only the first hit along each ray is what makes
self-occlusion automatic: the far side of the car, the wheels behind the body and the cabin floor
are never reported, because a nearer triangle of the same mesh already consumed the ray.

Why NumPy and not Embree
------------------------
The framework ships an Embree raycaster, ``avsectester.geometry.mesh.MeshRaycaster``, and it is
the right tool for the million-triangle NuRec scenes it was written for. For a phantom vehicle it
is the wrong trade:

* ``MeshRaycaster`` converts vertices and ray origins to ``float32`` and rescales the mesh by
  ``100 / bounding_box_extent`` before traversal. Our rays are snapped to an exact 0.2 degree
  grid, so that round trip adds avoidable error to the one quantity the shadow logic compares.
* It needs the optional ``nurec`` extra (``trimesh`` + ``embreex``), which is present in the
  Docker images but not in the host interpreter the offline figures and tests run under.

All rays share one origin (the sensor), which allows a far cheaper cull than a general BVH:
bucket triangles by the azimuth wedge they span and test a ray only against its own wedge. On the
80172-triangle ``real_car_painted.ply`` that turns ~96 M ray/triangle tests into a few million.
:func:`first_hit` applies it automatically and :func:`first_hit_bruteforce` is kept as the
reference the tests check it against.

Everything is in the right-handed sensor frame with the sensor at the origin.
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-12


def _validated_mesh(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces)
    if verts.ndim != 2 or verts.shape[1] != 3 or not np.isfinite(verts).all():
        raise ValueError("vertices must be finite with shape (N, 3)")
    if tris.ndim != 2 or tris.shape[1] != 3 or tris.dtype.kind not in "iu":
        raise ValueError("faces must be integer indices with shape (M, 3)")
    tris = tris.astype(np.int64, copy=False)
    if tris.size and (tris.min() < 0 or tris.max() >= len(verts)):
        raise ValueError("faces contain an invalid vertex index")
    return verts, tris


def _validated_directions(directions: np.ndarray) -> np.ndarray:
    dirs = np.asarray(directions, dtype=np.float64)
    if dirs.ndim != 2 or dirs.shape[1] != 3 or not np.isfinite(dirs).all():
        raise ValueError("directions must be finite with shape (N, 3)")
    lengths = np.linalg.norm(dirs, axis=1)
    if dirs.size and (lengths <= 0).any():
        raise ValueError("directions must be nonzero")
    return dirs / lengths[:, None]


def first_hit_bruteforce(directions: np.ndarray, vertices: np.ndarray, faces: np.ndarray,
                         *, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Reference first-hit query: every ray against every triangle.

    Returns ``(distance, triangle_index)``; a ray with no hit gets ``inf`` and ``-1``. Rays are
    normalized internally, so ``distance`` is a true Euclidean range from the origin. Triangles
    are treated as two-sided, because a phantom mesh may have inconsistent winding and the
    attacker does not care which way a facet faces.
    """
    verts, tris = _validated_mesh(vertices, faces)
    dirs = _validated_directions(directions)
    distance = np.full(len(dirs), np.inf, dtype=np.float64)
    index = np.full(len(dirs), -1, dtype=np.int64)
    if not len(tris) or not len(dirs):
        return distance, index

    v0 = verts[tris[:, 0]]
    edge1 = verts[tris[:, 1]] - v0
    edge2 = verts[tris[:, 2]] - v0
    for start in range(0, len(dirs), batch):
        stop = min(start + batch, len(dirs))
        hit, which = _moller_trumbore(dirs[start:stop], v0, edge1, edge2)
        distance[start:stop] = hit
        index[start:stop] = np.where(which >= 0, which, -1)
    return distance, index


def _moller_trumbore(dirs: np.ndarray, v0: np.ndarray, edge1: np.ndarray,
                     edge2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Moller-Trumbore for rays from the origin against a triangle set, vectorized both ways.

    ``dirs`` is ``(R, 3)`` unit vectors, the triangle arrays are ``(T, 3)``. Returns the nearest
    positive hit distance per ray and the winning triangle's index into the supplied set, or
    ``inf`` / ``-1`` where a ray misses every triangle.
    """
    # pvec = dir x edge2 -> (R, T, 3); the ray origin is the sensor, so tvec = -v0.
    pvec = np.cross(dirs[:, None, :], edge2[None, :, :])
    det = np.einsum("rtk,tk->rt", pvec, edge1)
    parallel = np.abs(det) < _EPS
    inv_det = np.divide(1.0, det, out=np.zeros_like(det), where=~parallel)

    tvec = -v0                                                    # origin - v0, origin == 0
    u = np.einsum("rtk,tk->rt", pvec, tvec) * inv_det
    qvec = np.cross(tvec[None, :, :], edge1[None, :, :])           # (1, T, 3), ray-independent
    v = np.einsum("rk,tk->rt", dirs, qvec[0]) * inv_det
    t = np.einsum("tk,tk->t", qvec[0], edge2)[None, :] * inv_det

    inside = (~parallel) & (u >= -_EPS) & (v >= -_EPS) & (u + v <= 1.0 + _EPS) & (t > 1e-9)
    candidates = np.where(inside, t, np.inf)
    which = np.argmin(candidates, axis=1)
    best = candidates[np.arange(len(dirs)), which]
    return best, np.where(np.isfinite(best), which, -1)


def _azimuth_buckets(verts: np.ndarray, tris: np.ndarray,
                     bucket_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Group triangles by the azimuth wedge they span, as a CSR-style (offsets, members) pair.

    A triangle is listed in every wedge its vertices reach. The span is computed on the wrapped
    circle, so a triangle straddling the +-pi seam is assigned the short way round rather than
    being smeared across all wedges.
    """
    corners = verts[tris]                                          # (T, 3, 3)
    az = np.arctan2(corners[:, :, 1], corners[:, :, 0])            # (T, 3) in [-pi, pi]
    lo = az.min(axis=1)
    hi = az.max(axis=1)
    # A span wider than pi really wraps the seam: re-measure it the short way.
    wraps = (hi - lo) > np.pi
    shifted = np.where(az < 0.0, az + 2.0 * np.pi, az)
    lo = np.where(wraps, shifted.min(axis=1), lo)
    hi = np.where(wraps, shifted.max(axis=1), hi)

    scale = bucket_count / (2.0 * np.pi)
    first = np.floor((lo + np.pi) * scale).astype(np.int64)
    last = np.floor((hi + np.pi) * scale).astype(np.int64)
    counts = last - first + 1
    counts = np.maximum(counts, 1)

    total = int(counts.sum())
    owners = np.repeat(np.arange(len(tris), dtype=np.int64), counts)
    within = np.arange(total, dtype=np.int64) - np.repeat(
        np.concatenate([[0], np.cumsum(counts)[:-1]]), counts)
    slots = (np.repeat(first, counts) + within) % bucket_count

    order = np.argsort(slots, kind="stable")
    members = owners[order]
    offsets = np.zeros(bucket_count + 1, dtype=np.int64)
    np.add.at(offsets, slots + 1, 1)
    np.cumsum(offsets, out=offsets)
    return offsets, members


def first_hit(directions: np.ndarray, vertices: np.ndarray, faces: np.ndarray,
              *, buckets: int = 0, batch: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """First-hit distance and triangle index per ray, accelerated by azimuth bucketing.

    Identical results to :func:`first_hit_bruteforce` (the tests assert this), just faster: each
    ray is tested only against triangles whose azimuth wedge it enters. ``buckets`` defaults to a
    size that keeps a few hundred triangles per wedge; pass 0 to choose automatically or 1 to
    disable the cull. A ray with no hit gets ``inf`` and ``-1``.
    """
    verts, tris = _validated_mesh(vertices, faces)
    dirs = _validated_directions(directions)
    distance = np.full(len(dirs), np.inf, dtype=np.float64)
    index = np.full(len(dirs), -1, dtype=np.int64)
    if not len(tris) or not len(dirs):
        return distance, index
    if buckets <= 0:
        buckets = int(np.clip(len(tris) // 256, 1, 720))
    if buckets <= 1:
        return first_hit_bruteforce(directions, vertices, faces, batch=256)

    offsets, members = _azimuth_buckets(verts, tris, buckets)
    v0_all = verts[tris[:, 0]]
    edge1_all = verts[tris[:, 1]] - v0_all
    edge2_all = verts[tris[:, 2]] - v0_all

    ray_az = np.arctan2(dirs[:, 1], dirs[:, 0])
    ray_slot = np.floor((ray_az + np.pi) * (buckets / (2.0 * np.pi))).astype(np.int64) % buckets
    for slot in np.unique(ray_slot):
        rays = np.flatnonzero(ray_slot == slot)
        local = members[offsets[slot]:offsets[slot + 1]]
        if not len(local):
            continue
        v0, e1, e2 = v0_all[local], edge1_all[local], edge2_all[local]
        # Bound the (rays x triangles x 3) temporaries rather than the ray count alone.
        step = max(1, int(batch * 1024 // max(len(local), 1)))
        for start in range(0, len(rays), step):
            chunk = rays[start:start + step]
            hit, which = _moller_trumbore(dirs[chunk], v0, e1, e2)
            distance[chunk] = hit
            index[chunk] = np.where(which >= 0, local[which], -1)
    return distance, index


__all__ = [
    "first_hit",
    "first_hit_bruteforce",
]
