"""Load a phantom vehicle mesh as triangles, preferring the framework's own loader.

:func:`avsectester.rendering.meshes.load_mesh_asset` is the framework's documented mesh entry
point and is used whenever it can be imported. It needs the ``rendering`` extra (``trimesh``),
which is present in the Docker images but not in the host interpreter that the offline figures
and the off-GPU tests run under, so this module falls back to a minimal reader for the one format
the shipped vehicle meshes actually use: ``binary_little_endian`` PLY.

The fallback reproduces ``load_mesh_asset``'s default conversion exactly rather than inventing
another convention. With ``forward_axis="+x"``, ``up_axis="+z"`` and ``scale=1`` the rotation it
builds is ``stack((+x, cross(+z, +x), +z))``, which is the identity, so the only transform left
is ``origin="bottom_center"``: centre the horizontal bounds and put the lowest vertex at z = 0.
Object coordinates are therefore x forward, y left, z up, bottom-centred, in metres -- the same
frame ``offline_validation.place`` expects.

Both shipped meshes are covered, and they differ in where colour lives:

* ``real_car.ply``          -- 162 vertices, 297 faces, per-**vertex** RGBA
* ``real_car_painted.ply``  -- 40289 vertices, 80172 faces, per-**face** RGBA

so :func:`load_vehicle_mesh` returns a per-triangle luminance either way, which is what a
ray-cast hit needs (a hit identifies a triangle, not a vertex).
"""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np

DEFAULT_CAR_PLY = (Path(__file__).resolve().parents[1] / "avsectester" / "implemented_attacks"
                   / "vehicle_insertion_attack" / "models" / "real_car_painted.ply")
'The denser of the two shipped vehicle meshes; the default phantom for ray casting.'

_PLY_SCALARS = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


def _bottom_center(vertices: np.ndarray) -> np.ndarray:
    """Apply ``load_mesh_asset``'s ``origin="bottom_center"`` offset."""
    lower, upper = vertices.min(axis=0), vertices.max(axis=0)
    offset = np.array([(lower[0] + upper[0]) / 2.0, (lower[1] + upper[1]) / 2.0, lower[2]])
    return vertices - offset


def _read_binary_ply(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Minimal ``binary_little_endian`` PLY reader -> ``(vertices, faces, face_luminance)``.

    Handles the two element layouts the shipped meshes use: a vertex element with optional RGBA
    properties, and a face element whose ``vertex_indices`` list may be followed by RGBA. Only
    triangle faces are accepted, which both meshes satisfy.
    """
    raw = path.read_bytes()
    marker = b"end_header\n"
    end = raw.find(marker)
    if end < 0:
        raise ValueError(f"{path.name}: no end_header found")
    header = raw[:end].decode("ascii", errors="replace")
    body = raw[end + len(marker):]
    if "binary_little_endian" not in header:
        raise ValueError(f"{path.name}: only binary_little_endian PLY is supported here; "
                         "install the rendering extra (trimesh) for other formats")

    elements: list[tuple[str, int, list[tuple[str, str]]]] = []
    for line in header.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "element":
            elements.append((parts[1], int(parts[2]), []))
        elif parts[0] == "property" and elements:
            # Stored as (type, name); a list property keeps its whole spec as the "name".
            elements[-1][2].append(("list", " ".join(parts[1:])) if parts[1] == "list"
                                   else (parts[1], parts[2]))

    offset = 0
    vertices = faces = face_rgb = vertex_rgb = None
    for name, count, properties in elements:
        if any(kind == "list" for kind, _ in properties):
            if name != "face":
                raise ValueError(f"{path.name}: unsupported list element {name!r}")
            # <count:uchar><3 x int32> then any trailing fixed-size properties (e.g. RGBA).
            spec = next(value for kind, value in properties if kind == "list").split()
            size_type, index_type = _PLY_SCALARS[spec[1]], _PLY_SCALARS[spec[2]]
            trailing = [(_PLY_SCALARS[kind], prop) for kind, prop in properties if kind != "list"]
            record = np.dtype([("n", size_type), ("v", index_type, 3)]
                              + [(prop, kind) for kind, prop in trailing])
            block = np.frombuffer(body, dtype=record, count=count, offset=offset)
            if count and not np.all(block["n"] == 3):
                raise ValueError(f"{path.name}: only triangle faces are supported")
            faces = block["v"].astype(np.int64)
            present = {prop for _, prop in trailing}
            if {"red", "green", "blue"} <= present:
                face_rgb = np.stack([block["red"], block["green"], block["blue"]], axis=1)
            offset += record.itemsize * count
            continue
        record = np.dtype([(prop, _PLY_SCALARS[kind]) for kind, prop in properties])
        block = np.frombuffer(body, dtype=record, count=count, offset=offset)
        if name == "vertex":
            vertices = np.stack([block["x"], block["y"], block["z"]], axis=1).astype(np.float64)
            if {"red", "green", "blue"} <= set(record.names or ()):
                vertex_rgb = np.stack([block["red"], block["green"], block["blue"]], axis=1)
        offset += record.itemsize * count

    if vertices is None or faces is None:
        raise ValueError(f"{path.name}: missing a vertex or face element")
    if face_rgb is not None:
        luminance = face_rgb.astype(np.float64).mean(axis=1) / 255.0
    elif vertex_rgb is not None:
        luminance = vertex_rgb.astype(np.float64).mean(axis=1)[faces].mean(axis=1) / 255.0
    else:
        luminance = np.full(len(faces), 0.5)
    return vertices, faces, luminance


def load_vehicle_mesh(path: str | Path | None = None,
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(vertices (V, 3), faces (F, 3), face_luminance (F,))`` in object coordinates.

    Object coordinates match ``load_mesh_asset(origin="bottom_center")``: x forward, y left,
    z up, horizontally centred with the lowest vertex at z = 0, in metres. ``face_luminance`` is
    a relative ~[0, 1] brightness per triangle, derived from face colours when the file carries
    them and otherwise averaged from its vertex colours.
    """
    mesh_path = Path(path) if path is not None else DEFAULT_CAR_PLY
    try:
        # load_mesh_asset imports trimesh lazily inside the call, so the optional dependency can
        # only be detected here, not at import time.
        from avsectester.rendering import load_mesh_asset

        asset = load_mesh_asset(mesh_path, category="car")
    except ImportError:
        vertices, faces, luminance = _read_binary_ply(mesh_path)
        return _bottom_center(vertices), faces, luminance

    chunks, offset = [], 0
    vertices_list, luminance_list = [], []
    for part in asset.parts:
        part_faces = np.asarray(part.faces, dtype=np.int64) + offset
        chunks.append(part_faces)
        vertices_list.append(np.asarray(part.vertices, dtype=np.float64))
        if part.vertex_colors is not None:
            per_vertex = np.asarray(part.vertex_colors)[:, :3].mean(axis=1) / 255.0
            luminance_list.append(per_vertex[np.asarray(part.faces, dtype=np.int64)].mean(axis=1))
        elif part.color is not None:
            value = float(np.asarray(part.color)[:3].mean()) / 255.0
            luminance_list.append(np.full(len(part.faces), value))
        else:
            luminance_list.append(np.full(len(part.faces), 0.5))
        offset += len(part.vertices)
    return (np.concatenate(vertices_list), np.concatenate(chunks),
            np.concatenate(luminance_list))


def place_object(points_obj: np.ndarray, *, distance_m: float, lateral_m: float, yaw_deg: float,
                 sensor_height_m: float) -> np.ndarray:
    """Rotate object-frame points by ``yaw_deg`` about z and move them into the sensor frame.

    Identical to ``offline_validation.place``, reimplemented only so the ray-cast path can place
    *vertices* without importing the rendering extra. The tests assert the two agree.
    """
    yaw = np.radians(yaw_deg)
    rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0.0],
                         [np.sin(yaw), np.cos(yaw), 0.0],
                         [0.0, 0.0, 1.0]])
    translation = np.array([distance_m, lateral_m, -sensor_height_m])
    return np.asarray(points_obj, dtype=np.float64) @ rotation.T + translation


__all__ = [
    "DEFAULT_CAR_PLY",
    "load_vehicle_mesh",
    "place_object",
]
