"""Pre-built 3D Gaussian-splat (3DGS) insertion assets and their file preparation.

A ``GaussianAsset`` holds a Gaussian point cloud ready for native rendering: the simulator writes
its PLY and places it, rather than sampling a mesh or primitive into Gaussians. ``load_gaussian_asset``
reads a normalized cloud, ``normalize_gaussian_ply`` prepares an arbitrary 3DGS cloud for it, and
``bake_ground_shadow`` adds a flat contact shadow under an asset so it grounds without the harmonizer.

The asset PLY is binary little-endian with exactly these fourteen ``float`` properties, in order:
``x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3`` -- a degree-0
cloud with positions, one diffuse color per splat, opacity, log-space scales and a ``wxyz`` rotation
quaternion. The file frame is x forward, y up, z right, with the longest bounding-box side equal to 1;
the real size in meters is supplied to ``load_gaussian_asset``. View-dependent terms are discarded,
because native rendering evaluates spherical harmonics in the world frame.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_CANONICAL = ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
              "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")
_SH_C0 = 0.28209479177387814  # zero-order real spherical-harmonic coefficient
_SHADOW_THICKNESS_M = 0.001  # vertical sigma of a flat shadow splat, matching the mesh sampler


@dataclass(frozen=True)
class GaussianAsset:
    """A pre-built Gaussian cloud with its object-from-track transform, extent and category.

    ``ply`` is the asset PLY in the fourteen-property layout. ``object_from_track`` is the four by
    four transform placing the stored cloud in the object frame (x forward, y left, z up).
    ``extent`` is the object's ``(length, width, height)`` axis-aligned size in meters, with a
    bottom-center origin like a mesh asset. ``category`` labels the inserted object, such as
    ``"vehicle"``.
    """

    ply: bytes
    object_from_track: np.ndarray
    extent: tuple[float, float, float]
    category: str

    def __post_init__(self) -> None:
        if not isinstance(self.category, str) or not self.category.strip():
            raise ValueError("GaussianAsset.category must be a nonempty string")


# ----------------------------------------------------------------- binary PLY read and write
def _read_ply(path: str | Path) -> dict[str, np.ndarray]:
    """Read a binary-little-endian all-``float`` PLY into ``{property: (N,) float64}``."""
    with open(path, "rb") as stream:
        raw = stream.read()
    marker = b"end_header\n"
    if marker not in raw:
        raise ValueError(f"{path} is not a PLY file")
    end = raw.index(marker) + len(marker)
    header = raw[:end].decode("ascii", "replace").splitlines()
    if header[0].strip() != "ply" or not any("binary_little_endian" in line for line in header):
        raise ValueError(f"{path} must be a binary little-endian PLY")
    properties = [line.split()[2] for line in header if line.startswith("property ")]
    if any(not line.startswith("property float") for line in header if line.startswith("property ")):
        raise ValueError(f"{path} must contain only 'property float' columns")
    count = next(int(line.split()[2]) for line in header if line.startswith("element vertex"))
    values = np.frombuffer(raw[end:end + count * len(properties) * 4], dtype="<f4")
    if values.size != count * len(properties):
        raise ValueError(f"{path} is truncated")
    table = values.reshape(count, len(properties))
    return {name: table[:, index].astype(np.float64) for index, name in enumerate(properties)}


def _pack_ply(columns: dict[str, np.ndarray]) -> bytes:
    """Serialize the fourteen canonical columns as a binary little-endian PLY."""
    missing = [name for name in _CANONICAL if name not in columns]
    if missing:
        raise ValueError(f"Gaussian PLY columns are missing {missing}")
    count = len(columns["x"])
    body = np.column_stack([columns[name] for name in _CANONICAL]).astype("<f4")
    header = ("ply\nformat binary_little_endian 1.0\n"
              + f"element vertex {count}\n"
              + "".join(f"property float {name}\n" for name in _CANONICAL)
              + "end_header\n").encode()
    return header + body.tobytes()


# ----------------------------------------------------------------- rotation helpers
def _axis_rotation(axis: str, degrees: float) -> np.ndarray:
    cosine, sine = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    matrices = {"x": np.array([[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]]),
                "y": np.array([[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]]),
                "z": np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])}
    if axis not in matrices:
        raise ValueError("A rotate token must start with x, y or z")
    return matrices[axis]


def _matrix_to_quaternion_wxyz(rotation: np.ndarray) -> np.ndarray:
    trace = rotation[0, 0] + rotation[1, 1] + rotation[2, 2]
    w = math.sqrt(max(0.0, 1 + trace)) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2])) / 2,
                      rotation[2, 1] - rotation[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - rotation[0, 0] + rotation[1, 1] - rotation[2, 2])) / 2,
                      rotation[0, 2] - rotation[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - rotation[0, 0] - rotation[1, 1] + rotation[2, 2])) / 2,
                      rotation[1, 0] - rotation[0, 1])
    return np.array([w, x, y, z])


def _quaternion_left_multiply(single: np.ndarray, many: np.ndarray) -> np.ndarray:
    """Rotate each ``wxyz`` quaternion in ``many`` (N, 4) by the single ``wxyz`` ``single``."""
    aw, ax, ay, az = single
    bw, bx, by, bz = many.T
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], axis=1)


# ----------------------------------------------------------------- public helpers
def normalize_gaussian_ply(input_path: str, output_path: str, *, rotate: tuple[str, ...] = (),
                           anchor: str = "center", min_opacity: float = 0.0,
                           crop_percentile: float = 0.0) -> dict:
    """Prepare an arbitrary 3DGS PLY as a Gaussian insertion asset and return its normalized size.

    The input is a binary 3DGS PLY with ``x, y, z, f_dc_*, opacity, scale_*, rot_*`` properties;
    higher-order ``f_rest_*`` terms are accepted and discarded. ``rotate`` applies axis-plus-degrees
    tokens left to right, for example ``("y90",)``, bringing the object's front onto x and up onto y.
    ``anchor`` ``"center"`` puts the bounding-box center at the origin, ``"base"`` its bottom center.
    ``min_opacity`` drops low-opacity splats and ``crop_percentile`` ignores that percent of extreme
    coordinates per axis when measuring the box. The output longest side is 1. Returns ``gaussians``,
    the normalized ``extent`` as ``(x, y, z)`` and the original ``longest_side``.
    """
    if anchor not in ("center", "base"):
        raise ValueError("anchor must be 'center' or 'base'")
    if not (np.isfinite(min_opacity) and 0.0 <= min_opacity < 1.0):
        raise ValueError("min_opacity must be in [0, 1)")
    if not (np.isfinite(crop_percentile) and 0.0 <= crop_percentile < 50.0):
        raise ValueError("crop_percentile must be in [0, 50)")
    columns = _read_ply(input_path)
    for required in ("x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2", *(f"rot_{i}" for i in range(4)),
                     "f_dc_0", "f_dc_1", "f_dc_2"):
        if required not in columns:
            raise ValueError(f"{input_path} is not a degree-0 3DGS PLY (missing {required!r})")
    if min_opacity > 0:
        keep = 1 / (1 + np.exp(-columns["opacity"])) >= min_opacity
        columns = {name: values[keep] for name, values in columns.items()}
    xyz = np.stack([columns["x"], columns["y"], columns["z"]], axis=1)
    quaternion = np.stack([columns[f"rot_{i}"] for i in range(4)], axis=1)
    norms = np.linalg.norm(quaternion, axis=1, keepdims=True)
    quaternion = quaternion / np.where(norms > 0, norms, 1.0)
    rotation = np.eye(3)
    for token in rotate:
        rotation = _axis_rotation(token[0].lower(), float(token[1:])) @ rotation
    xyz = xyz @ rotation.T
    quaternion = _quaternion_left_multiply(_matrix_to_quaternion_wxyz(rotation), quaternion)
    low = np.percentile(xyz, crop_percentile, axis=0)
    high = np.percentile(xyz, 100 - crop_percentile, axis=0)
    if crop_percentile > 0:
        inside = np.all((xyz >= low) & (xyz <= high), axis=1)
        columns = {name: values[inside] for name, values in columns.items()}
        xyz, quaternion = xyz[inside], quaternion[inside]
        low, high = xyz.min(axis=0), xyz.max(axis=0)
    if not len(xyz):
        raise ValueError("No Gaussians remain after filtering")
    center = (low + high) / 2
    if anchor == "base":
        center[1] = low[1]
    extent = high - low
    scale = 1.0 / extent.max()
    xyz = (xyz - center) * scale
    output = {name: columns[name].copy() for name in ("f_dc_0", "f_dc_1", "f_dc_2", "opacity")}
    output["x"], output["y"], output["z"] = xyz.T
    for i in range(4):
        output[f"rot_{i}"] = quaternion[:, i]
    for i in range(3):
        output[f"scale_{i}"] = columns[f"scale_{i}"] + math.log(scale)
    with open(output_path, "wb") as stream:
        stream.write(_pack_ply(output))
    normalized = extent * scale
    return {"gaussians": int(len(xyz)), "extent": tuple(float(value) for value in normalized),
            "longest_side": float(extent.max())}


def load_gaussian_asset(path: str | Path, *, size_m: float, category: str,
                        ground_shadow: Mapping[str, Any] | None = None) -> GaussianAsset:
    """Load a normalized Gaussian PLY as an insertion asset scaled to ``size_m`` meters.

    ``path`` is a PLY from ``normalize_gaussian_ply`` (longest side 1, x forward, y up, z right,
    center-anchored). ``size_m`` is the object's longest real side in meters. The extent is
    ``size_m`` times the normalized ``(x, z, y)`` sizes, giving ``(length, width, height)``, and the
    object-from-track transform lifts the centered cloud so its base rests on the placement ground.
    ``category`` labels the inserted object for tracking and metrics, such as ``"vehicle"``. When
    ``ground_shadow`` is given, its items are passed to ``bake_ground_shadow`` to add a flat contact
    shadow under the loaded asset, after the extent is measured, so the shadow never grows the
    collision box.
    """
    if not (np.isfinite(size_m) and size_m > 0):
        raise ValueError("size_m must be a positive finite number of meters")
    columns = _read_ply(path)
    missing = [name for name in _CANONICAL if name not in columns]
    if missing:
        raise ValueError(f"{path} is not a Gaussian insertion PLY (missing {missing})")
    xyz = np.stack([columns["x"], columns["y"], columns["z"]], axis=1)
    extent = xyz.max(axis=0) - xyz.min(axis=0)
    if not math.isclose(float(extent.max()), 1.0, abs_tol=2e-3):
        raise ValueError(f"{path} longest side is {extent.max():.3f}, not 1; "
                         "run normalize_gaussian_ply first")
    length, width, height = size_m * extent[0], size_m * extent[2], size_m * extent[1]
    object_from_track = np.eye(4)
    object_from_track[2, 3] = height / 2
    ply = _pack_ply({name: columns[name] for name in _CANONICAL})
    asset = GaussianAsset(ply, object_from_track, (float(length), float(width), float(height)), category)
    if ground_shadow is not None:
        asset = bake_ground_shadow(asset, **ground_shadow)
    return asset


def recolor_gaussian_asset(asset: GaussianAsset, rgb: tuple[float, float, float]) -> GaussianAsset:
    """Return a copy of ``asset`` with every splat set to one diffuse color, for coverage probes.

    The geometry, opacity, scales and rotations are unchanged; only the zero-order color is set, so a
    pure-white and a pure-black copy give an object's visible silhouette by subtraction.
    """
    columns = _read_ply_bytes(asset.ply)
    value = (np.asarray(rgb, dtype=np.float64) - 0.5) / _SH_C0
    for index in range(3):
        columns[f"f_dc_{index}"] = np.full(len(columns["x"]), value[index])
    return GaussianAsset(_pack_ply(columns), asset.object_from_track, asset.extent, asset.category)


def bake_ground_shadow(asset: GaussianAsset, *, opacity: float = 0.5, color: float = 0.0,
                       radius_scale: float = 1.0, softness: float = 1.5, lift_m: float = 0.02,
                       samples: int = 3000, seed: int = 0) -> GaussianAsset:
    """Return a copy of ``asset`` with a flat, soft contact shadow baked under its footprint.

    The shadow is a disc of dark, near-flat Gaussians at the asset's base plane, spanning its
    ``(length, width)`` footprint. Because it lives in the cloud, it renders perspective-correct and
    occluded and travels with the asset through every placement, so the object grounds without the
    position-dependent harmonizer and color can still come from the per-frame harmonizer.

    ``opacity`` is the peak alpha at the footprint center and ``color`` the shadow grey in
    ``[0, 1]`` (``0`` is black). ``radius_scale`` grows or shrinks the shadow relative to the
    footprint, ``softness`` sets how quickly alpha falls to zero at the rim (larger is softer),
    ``lift_m`` raises the shadow a few centimeters so it composites over the ground instead of
    z-fighting it, and ``samples`` splats are laid down with ``seed`` for a reproducible result. The
    asset's ``extent`` and ``object_from_track`` are unchanged, so the shadow never inflates the
    collision box; do not re-run ``normalize_gaussian_ply`` on a shadowed cloud, because at
    ``radius_scale`` above 1 its footprint may exceed the unit box.
    """
    if not (np.isfinite(opacity) and 0.0 < opacity <= 1.0):
        raise ValueError("opacity must be in (0, 1]")
    if not (np.isfinite(color) and 0.0 <= color <= 1.0):
        raise ValueError("color must be in [0, 1]")
    if not (np.isfinite(radius_scale) and radius_scale > 0):
        raise ValueError("radius_scale must be a positive number")
    if not (np.isfinite(softness) and softness >= 0):
        raise ValueError("softness must be a nonnegative number")
    if not (np.isfinite(lift_m) and lift_m >= 0):
        raise ValueError("lift_m must be a nonnegative number of meters")
    samples = int(samples)
    if samples < 1:
        raise ValueError("samples must be a positive integer")
    scale_m = float(max(asset.extent))  # the native renderer scales the unit cloud by this
    if scale_m <= 0:
        raise ValueError("asset.extent must be positive to size a shadow")
    columns = _read_ply_bytes(asset.ply)
    low = np.array([columns[axis].min() for axis in ("x", "y", "z")])
    high = np.array([columns[axis].max() for axis in ("x", "y", "z")])
    center_x, center_z = (low[0] + high[0]) / 2, (low[2] + high[2]) / 2
    semi_x, semi_z = (high[0] - low[0]) / 2 * radius_scale, (high[2] - low[2]) / 2 * radius_scale
    base_y = low[1] + lift_m / scale_m  # just above the base plane that rests on the ground
    rng = np.random.default_rng(seed)
    radius = np.sqrt(rng.random(samples))             # uniform area density across the unit disk
    angle = rng.random(samples) * (2 * math.pi)
    alpha = np.minimum(opacity * (1.0 - radius**2) ** softness, 0.999)
    keep = alpha > 1e-3
    radius, angle, alpha = radius[keep], angle[keep], alpha[keep]
    count = int(radius.size)
    if count == 0:
        return asset
    in_plane = max(math.sqrt(math.pi * semi_x * semi_z / count) * 0.6, 1e-4)
    thin = _SHADOW_THICKNESS_M / scale_m
    shadow = {
        "x": center_x + semi_x * radius * np.cos(angle),
        "y": np.full(count, base_y),
        "z": center_z + semi_z * radius * np.sin(angle),
        "opacity": np.log(alpha / (1.0 - alpha)),     # inverse sigmoid; alpha < 1 stays finite
        "scale_0": np.full(count, math.log(in_plane)),
        "scale_1": np.full(count, math.log(thin)),    # thin along the up-axis: a flat disc
        "scale_2": np.full(count, math.log(in_plane)),
        "rot_0": np.ones(count), "rot_1": np.zeros(count),
        "rot_2": np.zeros(count), "rot_3": np.zeros(count),
    }
    diffuse = (color - 0.5) / _SH_C0
    for index in range(3):
        shadow[f"f_dc_{index}"] = np.full(count, diffuse)
    merged = {name: np.concatenate([columns[name], shadow[name]]) for name in _CANONICAL}
    return GaussianAsset(_pack_ply(merged), asset.object_from_track, asset.extent, asset.category)


def _read_ply_bytes(data: bytes) -> dict[str, np.ndarray]:
    """Read canonical columns from asset PLY bytes already in the fourteen-property layout."""
    end = data.index(b"end_header\n") + len(b"end_header\n")
    count = int(data[:end].decode("ascii").split("element vertex ")[1].split()[0])
    table = np.frombuffer(data[end:end + count * len(_CANONICAL) * 4], dtype="<f4").reshape(count, -1)
    return {name: table[:, index].astype(np.float64) for index, name in enumerate(_CANONICAL)}


__all__ = ["GaussianAsset", "normalize_gaussian_ply", "load_gaussian_asset", "bake_ground_shadow"]
