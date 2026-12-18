"""Gaussian insertion-asset preparation and loading through the public rendering API."""
import math
import struct

import numpy as np
import pytest

from avsectester.rendering import GaussianAsset, bake_ground_shadow, load_gaussian_asset
from scripts.preparation.normalize_gaussian_ply import normalize_gaussian_ply

_SH_C0 = 0.28209479177387814

_BASE = ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
         "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")


def _write_3dgs(path, half_extents, *, center=(0., 0., 0.), extra=()):
    """Write a raw binary 3DGS PLY: eight corner splats spanning the given half extents."""
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    xyz = corners * np.asarray(half_extents) + np.asarray(center)
    columns = {"x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],
               "f_dc_0": np.full(8, 0.1), "f_dc_1": np.full(8, 0.2), "f_dc_2": np.full(8, 0.3),
               "opacity": np.full(8, 6.0), "scale_0": np.full(8, math.log(0.01)),
               "scale_1": np.full(8, math.log(0.01)), "scale_2": np.full(8, math.log(0.01)),
               "rot_0": np.ones(8), "rot_1": np.zeros(8), "rot_2": np.zeros(8), "rot_3": np.zeros(8)}
    for name in extra:
        columns[name] = np.full(8, 0.5)
    names = list(columns)
    header = ("ply\nformat binary_little_endian 1.0\nelement vertex 8\n"
              + "".join(f"property float {n}\n" for n in names) + "end_header\n").encode()
    body = np.column_stack([columns[n] for n in names]).astype("<f4").tobytes()
    path.write_bytes(header + body)
    return names


def _props(path):
    header = path.read_bytes().split(b"end_header")[0].decode()
    return [line.split()[2] for line in header.splitlines() if line.startswith("property ")]


def _read14(data):
    """Parse the fourteen-property asset PLY the public helpers produce."""
    end = data.index(b"end_header\n") + len(b"end_header\n")
    count = int(data[:end].decode().split("element vertex ")[1].split()[0])
    rows = np.frombuffer(data[end:end + count * 14 * 4], "<f4").reshape(count, 14)
    return {name: rows[:, index].astype(float) for index, name in enumerate(_BASE)}


def test_normalize_centers_unit_scales_and_keeps_canonical_columns(tmp_path):
    src, out = tmp_path / "raw.ply", tmp_path / "norm.ply"
    _write_3dgs(src, (1.0, 0.5, 0.25), center=(10., -4., 2.), extra=("f_rest_0", "f_rest_1", "nx"))
    info = normalize_gaussian_ply(str(src), str(out), anchor="center")
    assert info["gaussians"] == 8
    assert info["longest_side"] == pytest.approx(2.0)  # full X extent before scaling
    np.testing.assert_allclose(info["extent"], (1.0, 0.5, 0.25), atol=1e-6)
    assert _props(out) == list(_BASE)  # f_rest_* and nx are dropped
    cols = _read14(out.read_bytes())
    np.testing.assert_allclose([cols["x"].mean(), cols["y"].mean(), cols["z"].mean()], 0, atol=1e-6)
    assert cols["scale_0"][0] == pytest.approx(math.log(0.01) + math.log(0.5))  # log-space shift


def test_normalize_rotate_moves_long_axis_onto_x(tmp_path):
    src, out = tmp_path / "raw.ply", tmp_path / "norm.ply"
    _write_3dgs(src, (0.25, 0.5, 1.0))  # long axis on +Z
    info = normalize_gaussian_ply(str(src), str(out), rotate=("y90",))
    # y90 maps +Z onto +X, so the longest normalized component is now X.
    assert info["extent"][0] == pytest.approx(1.0) and max(info["extent"]) == pytest.approx(1.0)
    assert info["extent"][2] == pytest.approx(0.25, abs=1e-6)


def test_normalize_anchor_base_puts_bottom_at_origin(tmp_path):
    src, base, center = tmp_path / "raw.ply", tmp_path / "b.ply", tmp_path / "c.ply"
    _write_3dgs(src, (1.0, 0.5, 0.25))
    normalize_gaussian_ply(str(src), str(base), anchor="base")
    normalize_gaussian_ply(str(src), str(center), anchor="center")
    assert _read14(base.read_bytes())["y"].min() == pytest.approx(0.0, abs=1e-6)
    assert _read14(center.read_bytes())["y"].min() == pytest.approx(-0.25, abs=1e-6)


def test_normalize_rejects_bad_options_and_non_3dgs(tmp_path):
    src, out = tmp_path / "raw.ply", tmp_path / "o.ply"
    _write_3dgs(src, (1.0, 0.5, 0.25))
    for kwargs in ({"anchor": "middle"}, {"min_opacity": 1.0}, {"crop_percentile": 60.0}):
        with pytest.raises(ValueError):
            normalize_gaussian_ply(str(src), str(out), **kwargs)
    plain = tmp_path / "plain.ply"
    plain.write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
                      b"property float x\nproperty float y\nproperty float z\nend_header\n"
                      + struct.pack("<3f", 0, 0, 0))
    with pytest.raises(ValueError, match="not a degree-0 3DGS"):
        normalize_gaussian_ply(str(plain), str(out))


def test_load_scales_to_meters_and_lifts_to_ground(tmp_path):
    src, out = tmp_path / "raw.ply", tmp_path / "norm.ply"
    _write_3dgs(src, (1.0, 0.5, 0.25))  # extent (2, 1, 0.5) -> normalized (1, 0.5, 0.25)
    normalize_gaussian_ply(str(src), str(out), anchor="center")
    asset = load_gaussian_asset(str(out), size_m=4.0, category="vehicle")
    assert isinstance(asset, GaussianAsset)
    assert asset.category == "vehicle"
    # extent is (length=X, width=Z, height=Y) * size_m.
    np.testing.assert_allclose(asset.extent, (4.0, 1.0, 2.0), atol=1e-5)
    np.testing.assert_allclose(asset.object_from_track[:3, 3], (0., 0., 1.0), atol=1e-5)  # height / 2
    assert _read14(asset.ply)["x"].size == 8  # bytes carry the fourteen-property cloud
    with pytest.raises(ValueError, match="category"):
        load_gaussian_asset(str(out), size_m=4.0, category=" ")


def test_load_rejects_unnormalized_and_bad_size(tmp_path):
    raw = tmp_path / "raw.ply"
    _write_3dgs(raw, (1.0, 0.5, 0.25))
    with pytest.raises(ValueError, match="longest side"):
        load_gaussian_asset(str(raw), size_m=4.0, category="vehicle")  # not normalized (longest == 2)
    norm = tmp_path / "norm.ply"
    normalize_gaussian_ply(str(raw), str(norm))
    for bad in (0.0, -1.0, float("inf")):
        with pytest.raises(ValueError, match="size_m"):
            load_gaussian_asset(str(norm), size_m=bad, category="vehicle")


def _loaded_asset(tmp_path):
    src, out = tmp_path / "raw.ply", tmp_path / "norm.ply"
    _write_3dgs(src, (1.0, 0.5, 0.25))  # normalized (1, 0.5, 0.25): X long, Y up, Z wide
    normalize_gaussian_ply(str(src), str(out), anchor="center")
    return load_gaussian_asset(str(out), size_m=4.0, category="vehicle")


def test_bake_ground_shadow_adds_flat_dark_splats_under_the_footprint(tmp_path):
    asset = _loaded_asset(tmp_path)
    shadowed = bake_ground_shadow(asset, opacity=0.5, color=0.0, samples=800, seed=1)
    car, full = _read14(asset.ply), _read14(shadowed.ply)
    added = full["x"].size - car["x"].size
    assert added > 0
    # The shadow never grows the collision box or moves the ground lift.
    assert shadowed.extent == asset.extent
    np.testing.assert_array_equal(shadowed.object_from_track, asset.object_from_track)
    shadow = {name: values[car["x"].size:] for name, values in full.items()}
    # It sits just above the base plane (Y is up in the file frame) ...
    assert np.all(shadow["y"] >= car["y"].min())
    assert np.all(shadow["y"] <= car["y"].min() + 0.05)
    # ... within the X/Z footprint at radius_scale 1, is flat (thin along up-axis Y = scale_1) ...
    assert shadow["x"].max() <= car["x"].max() + 1e-6 and shadow["x"].min() >= car["x"].min() - 1e-6
    assert shadow["z"].max() <= car["z"].max() + 1e-6 and shadow["z"].min() >= car["z"].min() - 1e-6
    assert np.all(shadow["scale_1"] < shadow["scale_0"]) and np.all(shadow["scale_1"] < shadow["scale_2"])
    # ... and dark.
    np.testing.assert_allclose(0.5 + _SH_C0 * shadow["f_dc_0"], 0.0, atol=1e-6)


def test_bake_ground_shadow_is_deterministic_and_validates(tmp_path):
    asset = _loaded_asset(tmp_path)
    assert bake_ground_shadow(asset, seed=3, samples=200).ply == bake_ground_shadow(
        asset, seed=3, samples=200).ply
    for kwargs in ({"opacity": 0.0}, {"opacity": 1.5}, {"color": -0.1}, {"color": 2.0},
                   {"radius_scale": 0.0}, {"softness": -1.0}, {"lift_m": -0.1}, {"samples": 0}):
        with pytest.raises(ValueError):
            bake_ground_shadow(asset, **kwargs)


def test_load_gaussian_asset_bakes_optional_ground_shadow(tmp_path):
    src, out = tmp_path / "raw.ply", tmp_path / "norm.ply"
    _write_3dgs(src, (1.0, 0.5, 0.25))
    normalize_gaussian_ply(str(src), str(out), anchor="center")
    plain = load_gaussian_asset(str(out), size_m=4.0, category="vehicle")
    shaded = load_gaussian_asset(str(out), size_m=4.0, category="vehicle",
                                 ground_shadow={"samples": 300, "seed": 0})
    assert _read14(shaded.ply)["x"].size > _read14(plain.ply)["x"].size
    assert shaded.extent == plain.extent  # extent measured before the shadow is baked
