"""A plain benign object to insert, built from the existing planar ObjectAsset primitives.

PlanFuzz's objects are ordinary roadside items a bystander would ignore, such as a cardboard box.
``cardboard_box_asset`` builds one as a bottom-centred cuboid of textured faces, which every
insertion backend already supports (the NuRec simulator samples these faces into splats). An
attack may also be given any other ``ObjectAsset`` or ``MeshAsset`` instead.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from avsectester.rendering import ObjectAsset, PlaneSurface
from avsectester.validation import require_positive_number

_CARDBOARD = (176, 148, 108, 255)


def _face(corners: Sequence[Sequence[float]], color: tuple[int, int, int, int]) -> PlaneSurface:
    texture = np.full((8, 8, 4), color, dtype=np.uint8)
    return PlaneSurface(np.asarray(corners, dtype=float), texture)


def cardboard_box_asset(length_m: float = 0.5, width_m: float = 0.5, height_m: float = 0.5, *,
                        color: tuple[int, int, int, int] = _CARDBOARD,
                        category: str = "box") -> ObjectAsset:
    """Build a closed-looking cardboard box with its bottom at z=0 and footprint on the origin.

    ``length_m`` is along +X (the object's forward axis), ``width_m`` along +Y and ``height_m``
    along +Z. The four sides and the top are textured; the unseen underside is omitted. Each
    dimension must be a positive length in meters.
    """
    for name, value in (("length_m", length_m), ("width_m", width_m), ("height_m", height_m)):
        require_positive_number(value, name)
    if (len(color) != 4 or any(not isinstance(channel, int) or not 0 <= channel <= 255
                               for channel in color)):
        raise ValueError("color must be four integer RGBA channels in [0, 255]")
    hl, hw, top = length_m / 2, width_m / 2, height_m
    faces = (
        [[hl, -hw, top], [hl, hw, top], [hl, hw, 0], [hl, -hw, 0]],       # front (+X)
        [[-hl, hw, top], [-hl, -hw, top], [-hl, -hw, 0], [-hl, hw, 0]],   # back (-X)
        [[-hl, hw, top], [hl, hw, top], [hl, hw, 0], [-hl, hw, 0]],       # left (+Y)
        [[hl, -hw, top], [-hl, -hw, top], [-hl, -hw, 0], [hl, -hw, 0]],   # right (-Y)
        [[-hl, hw, top], [hl, hw, top], [hl, -hw, top], [-hl, -hw, top]],  # top (+Z)
    )
    return ObjectAsset.from_surfaces(tuple(_face(face, tuple(color)) for face in faces), category)


__all__ = [
    'cardboard_box_asset',
]
