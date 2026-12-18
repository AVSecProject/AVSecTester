"""Simulator-independent world objects, planar rendering and appearance compositing."""

from .meshes import MeshAsset, MeshPart, load_mesh_asset
from .gaussians import GaussianAsset, bake_ground_shadow, load_gaussian_asset, normalize_gaussian_ply
from .objects import ObjectAsset, PlacedObject, PlaneSurface
from .harmonizers import (
    ClassicHarmonizer, DiffusionHarmonizer, ExposureHarmonizer, Harmonizer, PCTNetHarmonizer,
    validated_harmonizer,
)
from .surfaces import render_surfaces
from .compositing import (
    CompositePlan, CompositeResult, ObjectComposition, ObjectVisibility, blend_rgba, composite_objects,
    plan_composite,
)
from .textures import STOP_SIGN_FACE, CheckerboardTexture, Texture, load_rgba_image


__all__ = [
    'MeshPart',
    'MeshAsset',
    'load_mesh_asset',
    'GaussianAsset',
    'load_gaussian_asset',
    'normalize_gaussian_ply',
    'bake_ground_shadow',
    'ObjectAsset',
    'PlacedObject',
    'PlaneSurface',
    'ClassicHarmonizer',
    'DiffusionHarmonizer',
    'ExposureHarmonizer',
    'Harmonizer',
    'PCTNetHarmonizer',
    'validated_harmonizer',
    'render_surfaces',
    'CompositePlan',
    'CompositeResult',
    'ObjectComposition',
    'ObjectVisibility',
    'blend_rgba',
    'composite_objects',
    'plan_composite',
    'STOP_SIGN_FACE',
    'CheckerboardTexture',
    'Texture',
    'load_rgba_image',
]
