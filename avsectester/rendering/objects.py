"""Textured world-object descriptions, independent of simulators and attacks."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from avsectester.validation import require_nonnegative_integer
from avsectester.geometry.poses import validated_transform
from .harmonizers import Harmonizer, validated_harmonizer
from .gaussians import GaussianAsset
from .meshes import MeshAsset
from .textures import Texture, load_rgba_image


def _post_texture(height_pixels: int = 256, width_pixels: int = 16,
              color: tuple = (150, 152, 155)) -> np.ndarray:
    """A galvanized sign post texture: flat grey, shaded across its width like a round/U-channel post."""
    shade = 0.65 + 0.35 * np.sin(np.linspace(0.15, math.pi - 0.15, width_pixels))  # darker at the edges
    img = np.zeros((height_pixels, width_pixels, 4), np.uint8)
    img[..., :3] = (np.asarray(color, np.float32)[None, None, :] * shade[None, :, None]).astype(np.uint8)
    img[..., 3] = 255
    return img


@dataclass(frozen=True)
class PlaneSurface:
    """A textured rectangle, with corners ordered TL, TR, BR, BL from its front.

    Asset surfaces use local coordinates. Resolved surfaces use world coordinates.
    ``nominal_texture`` is the optional unmodified appearance of an edited texture, with the
    same shape and alpha. ``editable_mask`` is a boolean array at the texture resolution.
    RGB differences are allowed only at its true texels. With a nominal texture, an omitted
    mask makes the entire surface editable. A surface without a nominal texture has no
    editable texels.
    """

    corners: np.ndarray
    texture: np.ndarray
    nominal_texture: np.ndarray | None = None
    editable_mask: np.ndarray | None = None

    def __post_init__(self):
        corners = np.array(self.corners, dtype=float, copy=True)
        texture = np.array(self.texture, copy=True)
        if corners.shape != (4, 3) or not np.isfinite(corners).all():
            raise ValueError("corners must be four finite three-dimensional points")
        if texture.ndim != 3 or texture.shape[2] != 4 or 0 in texture.shape:
            raise ValueError("texture must be a nonempty RGBA image")
        if texture.dtype != np.uint8:
            raise ValueError("texture must use uint8 RGBA values")
        u, v = corners[1] - corners[0], corners[3] - corners[0]
        scale = np.linalg.norm(u) * np.linalg.norm(v)
        if scale <= 0 or not np.isclose(u @ v, 0.0, atol=1e-8 * scale):
            raise ValueError("surface edges must form a nondegenerate rectangle")
        if not np.allclose(corners[2], corners[1] + corners[3] - corners[0]):
            raise ValueError("surface corners must form a rectangle in TL, TR, BR, BL order")
        corners.setflags(write=False)
        texture.setflags(write=False)
        object.__setattr__(self, "corners", corners)
        object.__setattr__(self, "texture", texture)
        if self.nominal_texture is None and self.editable_mask is not None:
            raise ValueError("editable_mask requires a nominal_texture")
        if self.nominal_texture is not None:
            nominal = np.array(self.nominal_texture, copy=True)
            if (nominal.dtype != np.uint8 or nominal.shape != texture.shape
                    or not np.array_equal(nominal[..., 3], texture[..., 3])):
                raise ValueError("nominal_texture must be uint8 RGBA with the texture's shape and alpha")
            if self.editable_mask is not None:
                mask = np.array(self.editable_mask, copy=True)
                if mask.dtype != bool or mask.shape != texture.shape[:2]:
                    raise ValueError("editable_mask must be bool at the texture's height and width")
                if not np.array_equal(texture[~mask, :3], nominal[~mask, :3]):
                    raise ValueError("texture RGB must match nominal_texture outside editable_mask")
                mask.setflags(write=False)
                object.__setattr__(self, "editable_mask", mask)
            nominal.setflags(write=False)
            object.__setattr__(self, "nominal_texture", nominal)

    @property
    def editable_texels(self) -> np.ndarray:
        """Boolean texels at the texture resolution whose colors may differ from the nominal texture."""
        if self.nominal_texture is None:
            return np.zeros(self.texture.shape[:2], dtype=bool)
        if self.editable_mask is None:
            return np.ones(self.texture.shape[:2], dtype=bool)
        return self.editable_mask


@dataclass(frozen=True)
class ObjectAsset:
    """Local rectangular faces in x-forward, y-left, z-up axes, with bottom-center origin.

    ``extent`` gives full (length, width, height). The horizontal footprint is centered on
    the origin and the bottom is z=0. A planar object may have zero extent on one axis.
    """

    surfaces: tuple[PlaneSurface, ...]
    extent: tuple[float, float, float]
    category: str

    def __post_init__(self) -> None:
        surfaces = tuple(self.surfaces)
        if not surfaces or any(not isinstance(surface, PlaneSurface) for surface in surfaces):
            raise ValueError("ObjectAsset requires at least one PlaneSurface")
        if not isinstance(self.category, str) or not self.category.strip():
            raise ValueError("ObjectAsset.category must be a nonempty string")
        extent = np.asarray(self.extent, dtype=float)
        if extent.shape != (3,) or not np.isfinite(extent).all() or (extent < 0).any():
            raise ValueError("ObjectAsset.extent must contain three finite nonnegative dimensions")
        corners = np.concatenate([surface.corners for surface in surfaces])
        lower = np.array([-extent[0] / 2, -extent[1] / 2, 0.])
        upper = np.array([extent[0] / 2, extent[1] / 2, extent[2]])
        if np.any(corners < lower - 1e-6) or np.any(corners > upper + 1e-6):
            raise ValueError("ObjectAsset surfaces must lie inside its bottom-centred bounding box")
        object.__setattr__(self, "surfaces", surfaces)
        object.__setattr__(self, "extent", tuple(float(value) for value in extent))

    @classmethod
    def from_surfaces(cls, surfaces: Sequence[PlaneSurface], category: str) -> ObjectAsset:
        """Infer full extent from local corners without moving the bottom-center origin."""
        surfaces = tuple(surfaces)
        if not surfaces or any(not isinstance(surface, PlaneSurface) for surface in surfaces):
            raise ValueError("ObjectAsset requires at least one PlaneSurface")
        corners = np.concatenate([surface.corners for surface in surfaces])
        extent = (2 * np.max(np.abs(corners[:, 0])), 2 * np.max(np.abs(corners[:, 1])),
                  np.max(corners[:, 2]))
        return cls(surfaces, extent, category)

    @classmethod
    def from_panel(
        cls, texture: np.ndarray | str | Path | Texture, *, category: str, width_m: float,
        mount_height_m: float = 0.0, post_count: int = 0, post_width_m: float = 0.07,
        nominal_texture: np.ndarray | str | Path | Texture | None = None,
        editable_mask: np.ndarray | None = None,
    ) -> ObjectAsset:
        """Build a +X-facing panel and optional support posts above a ground-level origin.

        The image's aspect ratio determines the face height. Posts stand 3 cm behind
        the face and reach its center. Several posts are spaced across +/-35% of its
        width. Surfaces list the posts first and the panel last. ``nominal_texture`` is
        the panel's unmodified appearance. ``editable_mask`` limits edits to selected texels on
        the panel. The panel has no rear face, so it shows its front colors from behind.
        See PlaneSurface.
        """
        face = load_rgba_image(texture)
        nominal = None if nominal_texture is None else load_rgba_image(nominal_texture)
        if not np.isfinite([width_m, mount_height_m, post_width_m]).all():
            raise ValueError("Panel dimensions must be finite")
        if width_m <= 0 or mount_height_m < 0 or post_width_m <= 0:
            raise ValueError("Panel width_m and post_width_m must be positive, mount_height_m nonnegative")
        require_nonnegative_integer(post_count, "post_count")
        height = width_m * face.shape[0] / face.shape[1]

        def rectangle(x, y, width, bottom, top, image, nominal=None, editable=None):
            return PlaneSurface(np.array([
                [x, y - width / 2, top], [x, y + width / 2, top],
                [x, y + width / 2, bottom], [x, y - width / 2, bottom],
            ]), image, nominal, editable)

        surfaces = []
        if post_count:
            offsets = [0.0] if post_count == 1 else np.linspace(-0.35, 0.35, post_count) * width_m
            for offset in offsets:
                surfaces.append(rectangle(-0.03, offset, post_width_m, 0,
                                          mount_height_m + height / 2, _post_texture()))
        surfaces.append(rectangle(0, 0, width_m, mount_height_m,
                                  mount_height_m + height, face, nominal, editable_mask))
        return cls.from_surfaces(surfaces, category)


@dataclass(frozen=True)
class PlacedObject:
    """One asset at a rigid world-from-object transform with its own optional harmonizer."""

    object_id: str
    asset: ObjectAsset | MeshAsset | GaussianAsset
    world_from_object: np.ndarray
    harmonizer: Harmonizer | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.object_id, str) or not self.object_id:
            raise ValueError("PlacedObject.object_id must be a nonempty string")
        if not isinstance(self.asset, (ObjectAsset, MeshAsset, GaussianAsset)):
            raise TypeError("PlacedObject.asset must be ObjectAsset, MeshAsset or GaussianAsset")
        validated_harmonizer(self.harmonizer, "object")
        object.__setattr__(self, "world_from_object", validated_transform(self.world_from_object))

    def world_surfaces(self) -> tuple[PlaneSurface, ...]:
        """Return planar asset surfaces with world coordinates.

        Only ObjectAsset has planar surfaces; mesh and Gaussian assets raise TypeError.
        """
        if isinstance(self.asset, (MeshAsset, GaussianAsset)):
            raise TypeError("Only ObjectAsset has planar world_surfaces")
        rotation, translation = self.world_from_object[:3, :3], self.world_from_object[:3, 3]
        return tuple(replace(surface, corners=surface.corners @ rotation.T + translation)
                     for surface in self.asset.surfaces)

    def world_mesh(self) -> tuple[np.ndarray, np.ndarray]:
        """Return mesh vertices in world coordinates and concatenated triangle indices.

        Parts retain their vertex and face order, with face indices offset into the combined
        vertex array. Both arrays are independent copies. Non-mesh assets raise TypeError.
        """
        if not isinstance(self.asset, MeshAsset):
            raise TypeError("Only MeshAsset has a triangle world_mesh")
        rotation, translation = self.world_from_object[:3, :3], self.world_from_object[:3, 3]
        vertices, faces = [], []
        offset = 0
        for part in self.asset.parts:
            vertices.append(part.vertices @ rotation.T + translation)
            faces.append(part.faces + offset)
            offset += len(part.vertices)
        return np.concatenate(vertices), np.concatenate(faces)


__all__ = [
    'PlaneSurface',
    'ObjectAsset',
    'PlacedObject',
]
