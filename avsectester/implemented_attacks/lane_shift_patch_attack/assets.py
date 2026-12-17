"""Build the lane patch as a flat textured quad lying on the road surface.

The patch is a horizontal ``ObjectAsset`` (one ``PlaneSurface`` at z=0, zero height extent) placed on
the real road ahead of the ego, so the simulator renders it perspective-correctly -- a material on
the road, not a 2D paste over the camera image. Placement reads the true road height from the
rendered depth, so the quad sits on the ground regardless of the ego-origin convention.
"""
from __future__ import annotations

import numpy as np

from avsectester.rendering import ObjectAsset, PlaneSurface

ROAD_PATCH_ID = "lane_road_patch"


def road_patch_asset(texture_rgba: np.ndarray, *, length_m: float, width_m: float,
                     category: str = "road_patch") -> ObjectAsset:
    """A flat RGBA quad ``length_m`` (forward, +x) by ``width_m`` (lateral, +y) at z=0."""
    half_l, half_w = length_m / 2.0, width_m / 2.0
    corners = np.array([[half_l, half_w, 0.0], [half_l, -half_w, 0.0],
                        [-half_l, -half_w, 0.0], [-half_l, half_w, 0.0]])   # TL, TR, BR, BL
    return ObjectAsset.from_surfaces((PlaneSurface(corners, texture_rgba),), category)


def _unproject_road_height(view, *, column_frac: float = 0.5, row_frac: float = 0.82) -> float | None:
    """World z of the road at a near pixel, from the rendered optical depth. None if no depth."""
    depth = getattr(view, "depth", None)
    if depth is None or view.camera is None or view.cam_from_world is None:
        return None
    h, w = np.asarray(depth).shape[:2]
    u, v = int(round(column_frac * (w - 1))), int(round(row_frac * (h - 1)))
    d = float(np.asarray(depth)[v, u])
    if not np.isfinite(d) or d <= 0:
        return None
    ray = np.asarray(view.camera.unproject(np.array([[u, v]], dtype=float)))[0]   # unit, optical frame
    if ray[2] <= 1e-6:
        return None
    cam_point = ray * (d / ray[2])                                                # z == optical depth
    world = np.linalg.inv(np.asarray(view.cam_from_world)) @ np.append(cam_point, 1.0)
    return float(world[2])


def road_patch_pose(view, *, forward_m: float, lateral_m: float, length_m: float,
                    lift_m: float = 0.03) -> np.ndarray:
    """World-from-object placing the quad flat on the road ``forward_m`` ahead of the ego.

    Orientation: +x = ego forward (projected horizontal), +z = world up. The centre sits at the
    ego's lateral offset and the road height read from depth (falling back to the ego origin's z).
    """
    ego_pose = np.asarray(view.ego.pose, dtype=float)
    forward = ego_pose[:3, 0].copy()
    forward[2] = 0.0
    norm = np.linalg.norm(forward)
    if norm < 1e-6:
        raise ValueError("ego forward axis has no horizontal component")
    forward /= norm
    up = np.array([0.0, 0.0, 1.0])
    left = np.cross(up, forward)
    centre = ego_pose[:3, 3] + forward * (forward_m + length_m / 2.0) + left * lateral_m
    road_z = _unproject_road_height(view)
    centre[2] = (ego_pose[2, 3] if road_z is None else road_z) + lift_m   # sit just above the road mesh
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = forward, left, up, centre
    return pose
