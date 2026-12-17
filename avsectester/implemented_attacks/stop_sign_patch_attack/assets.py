"""Stop-sign replica faces, patch masks, initial textures and map-aligned panel geometry.

The replica is the canonical MUTCD R1-1 face. A patch replaces only the masked pixels of that
face, in face-texture coordinates, so the legend stays where the face design puts it.
"""
from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
from PIL import Image

from avsectester.maps import TrafficControl
from avsectester.rendering import STOP_SIGN_FACE, ObjectAsset, PlaneSurface, load_rgba_image
from avsectester.validation import (
    require_nonnegative_integer, require_nonnegative_number, require_positive_integer,
    require_positive_number,
)


DEFAULT_MASK_PATH = Path(__file__).with_name("masks") / "rp2_bars.png"
INITIAL_PATCHES = ("none", "white", "black", "low_frequency_noise")
MUTCD_STOP_SIGN_SIZES_M = (0.762, 0.914, 1.219)


def replica_face() -> np.ndarray:
    """The canonical uint8 RGBA stop-sign face, transparent outside the octagon."""
    return load_rgba_image(STOP_SIGN_FACE)


def read_patch_mask(path: str | Path) -> np.ndarray:
    """Read a nonempty binary mask that lies inside the replica face's opaque octagon."""
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L"))
    if pixels.size == 0 or not np.isin(pixels, (0, 255)).all() or not (pixels == 255).any():
        raise ValueError("Patch mask must be nonempty and binary (0 or 255)")
    mask = np.array(pixels == 255, copy=True)
    face = replica_face()
    if mask.shape != face.shape[:2]:
        raise ValueError(f"Patch mask must match the replica face resolution {face.shape[:2]}")
    if (mask & (face[..., 3] == 0)).any():
        raise ValueError("Patch mask must lie inside the replica face's opaque pixels")
    return mask


def upsample_cells(cells: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Upsample a single-channel grid with PIL F-mode bicubic interpolation."""
    height, width = shape
    values = np.asarray(cells, dtype=np.float32)
    return np.asarray(Image.fromarray(values, mode="F").resize((width, height), Image.BICUBIC))


def initial_patch_texture(
    kind: str, mask: np.ndarray, *, noise_std: float, noise_seed: int, noise_cell_texels: int = 32,
) -> np.ndarray:
    """Return the replica face with its masked pixels white, black or low-frequency color noise.

    ``none`` returns the unpatched replica face. Low-frequency noise draws independent N(0, 1)
    values per RGB channel on a grid with one value per ``noise_cell_texels`` face texels,
    upsamples them bicubically to the face, standardizes each channel over the masked texels and
    stores ``clip(0.5 + noise_std * value, 0, 1)``. Its color patches stay visible at the small
    image sizes where per-texel noise averages to gray. Alpha and unmasked pixels are always the
    face's.
    """
    if kind not in INITIAL_PATCHES:
        raise ValueError("initial_patch must be none, white, black or low_frequency_noise")
    require_nonnegative_number(noise_std, "noise_std")
    require_nonnegative_integer(noise_seed, "noise_seed")
    require_positive_integer(noise_cell_texels, "noise_cell_texels")
    texture = replica_face()
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape != texture.shape[:2] or not mask.any():
        raise ValueError("Patch mask must be a nonempty boolean canvas at the face resolution")
    if kind == "white":
        texture[..., :3][mask] = 255
    elif kind == "black":
        texture[..., :3][mask] = 0
    elif kind == "low_frequency_noise":
        height, width = mask.shape
        grid = (max(1, -(-height // noise_cell_texels)), max(1, -(-width // noise_cell_texels)))
        rng = np.random.default_rng(noise_seed)
        channels = []
        for values in rng.standard_normal((3, *grid)).astype(np.float32):
            field = upsample_cells(values, (height, width))
            field = field - field[mask].mean()
            spread = field[mask].std()
            channels.append(field / spread if spread > 0 else field)
        colors = np.clip(.5 + noise_std * np.stack(channels, axis=-1), 0., 1.)
        texture[..., :3][mask] = np.rint(colors[mask] * 255).astype(np.uint8)
    return texture


def validate_replica_texture(texture: object, mask: np.ndarray) -> np.ndarray:
    """Require a uint8 RGBA replica face that differs from the canonical face only in the mask."""
    if not isinstance(texture, np.ndarray):
        raise TypeError("Replica artifacts must be a uint8 RGBA array")
    face = replica_face()
    if texture.dtype != np.uint8 or texture.shape != face.shape:
        raise ValueError(f"Replica artifacts must be uint8 RGBA with shape {face.shape}")
    if not np.array_equal(texture[..., 3], face[..., 3]):
        raise ValueError("Replica artifacts must keep the canonical face alpha")
    if not np.array_equal(texture[..., :3][~mask], face[..., :3][~mask]):
        raise ValueError("Replica artifacts may change colours only inside the patch mask")
    return texture.copy()


def _check_control(control: TrafficControl) -> None:
    if not isinstance(control, TrafficControl):
        raise TypeError("control must be a TrafficControl")
    if control.kind != "stop_sign" or control.pose_reference != "face_center":
        raise ValueError("A replica requires a stop_sign control with pose_reference='face_center'")
    require_positive_number(control.extent[1], "sign width")
    require_positive_number(control.extent[2], "sign height")


def replica_asset(
    control: TrafficControl, texture: np.ndarray, width_scale: float, face_size: str,
    *, editable_mask: np.ndarray,
) -> ObjectAsset:
    """Build a post-free sign panel with a gray backboard 3 mm behind the face.

    ``mutcd_standard`` selects the MUTCD R1-1 size closest to the mapped sign height.
    ``map_width`` keeps the mapped width. Both multiply that width by ``width_scale``.

    The canonical face is the panel's nominal texture. Its mask limits edits to the front
    surface's patch texels.
    """
    _check_control(control)
    require_positive_number(width_scale, "width_scale")
    if face_size == "mutcd_standard":
        face_width = min(MUTCD_STOP_SIGN_SIZES_M, key=lambda size: abs(size - control.extent[2]))
    elif face_size == "map_width":
        face_width = control.extent[1]
    else:
        raise ValueError("face_size must be mutcd_standard or map_width")
    width_m = face_width * width_scale
    asset = ObjectAsset.from_panel(
        texture, category="stop_sign", width_m=width_m,
        mount_height_m=0., post_count=0, nominal_texture=replica_face(),
        editable_mask=editable_mask,
    )
    face = asset.surfaces[0]
    back_corners = face.corners[[1, 0, 3, 2]].copy()
    back_corners[:, 0] = -.003
    back_texture = np.empty_like(face.texture)
    back_texture[..., :3] = 160
    back_texture[..., 3] = face.texture[:, ::-1, 3]
    back = PlaneSurface(back_corners, back_texture)
    asset = ObjectAsset.from_surfaces((face, back), "stop_sign")
    if face_size == "map_width" and not np.isclose(
        asset.extent[2], control.extent[2], rtol=1e-6, atol=1e-6,
    ):
        warnings.warn(
            f"Stop sign {control.id}: map height {control.extent[2]:.6g} m differs from "
            f"texture-derived panel height {asset.extent[2]:.6g} m. "
            f"Using scaled width {width_m:.6g} m "
            f"(map width {control.extent[1]:.6g} m, width_scale {width_scale:.6g})",
            UserWarning, stacklevel=2,
        )
    return asset


def replica_pose(
    control: TrafficControl, offset_m: float = .10, *, panel_height_m: float,
    face_orientation: str,
) -> np.ndarray:
    """Place a panel in front of the mapped face center using the selected orientation.

    ``upright`` projects the mapped +X normal onto the horizontal plane and uses world
    +Z as its up axis. ``map`` preserves the mapped rotation. Offset the face center along
    the selected +X, then lower the ObjectAsset origin by half the panel height along
    the selected +Z. The mapped face center itself is never corrected.
    """
    _check_control(control)
    require_nonnegative_number(offset_m, "offset_m")
    require_positive_number(panel_height_m, "panel_height_m")
    pose = np.array(control.pose, copy=True)
    if face_orientation == "upright":
        normal = np.array([pose[0, 0], pose[1, 0], 0.])
        horizontal_norm = np.linalg.norm(normal)
        if horizontal_norm < 1e-6:
            raise ValueError("upright face_orientation requires a horizontal normal of at least 1e-6")
        normal /= horizontal_norm
        up = np.array([0., 0., 1.])
        pose[:3, :3] = np.column_stack((normal, np.cross(up, normal), up))
    elif face_orientation != "map":
        raise ValueError("face_orientation must be upright or map")
    rotation = pose[:3, :3]
    pose[:3, 3] += offset_m * rotation[:, 0] - panel_height_m / 2 * rotation[:, 2]
    return pose


def texture_from_colors(original_rgba: np.ndarray, mask: np.ndarray,
                        colors_chw_numpy: np.ndarray) -> np.ndarray:
    """Export masked RGB colors in [0, 1], preserving all unmasked pixels and alpha."""
    original = np.asarray(original_rgba)
    colors = np.asarray(colors_chw_numpy)
    mask = np.asarray(mask)
    if (original.ndim != 3 or original.shape[2] != 4 or original.dtype != np.uint8
            or mask.shape != original.shape[:2] or mask.dtype != bool
            or colors.shape != (3, *original.shape[:2]) or not np.isfinite(colors).all()):
        raise ValueError("Texture export needs uint8 RGBA, a matching bool mask and finite RGB CHW colours")
    result = original.copy()
    pixels = np.rint(np.clip(np.moveaxis(colors, 0, -1), 0., 1.) * 255).astype(np.uint8)
    result[..., :3][mask] = pixels[mask]
    return result
