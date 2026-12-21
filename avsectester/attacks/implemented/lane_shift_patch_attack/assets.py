"""Build the horizontal textured surface of a lane patch."""

from __future__ import annotations

import numpy as np

from avsectester.rendering import ObjectAsset, PlaneSurface

ROAD_PATCH_ID = "lane_road_patch"


def road_patch_asset(
    texture_rgba: np.ndarray, *, length_m: float, width_m: float,
) -> ObjectAsset:
    """Return a flat patch with its long axis along local positive x."""
    half_length, half_width = length_m / 2, width_m / 2
    corners = np.array([
        [half_length, half_width, 0.], [half_length, -half_width, 0.],
        [-half_length, -half_width, 0.], [-half_length, half_width, 0.],
    ])
    return ObjectAsset.from_surfaces((PlaneSurface(corners, texture_rgba),), "road_patch")
