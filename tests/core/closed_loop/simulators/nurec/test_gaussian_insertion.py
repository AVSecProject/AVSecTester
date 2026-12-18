"""Pre-built Gaussian insertion assets at the public NRE asset boundary."""
import math

import numpy as np

from avsectester.closed_loop.simulators.nurec import NuRecRenderer
from avsectester.geometry.poses import make_pose
from avsectester.rendering import PlacedObject, load_gaussian_asset
from scripts.preparation.normalize_gaussian_ply import normalize_gaussian_ply
from tests.fakes import NuRecRpcBoundary, decode_gaussian_ply


def _write_raw_3dgs(path):
    """A small raw 3DGS PLY: eight corner splats, long axis on X, before normalization."""
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    xyz = corners * np.array([1.0, 0.5, 0.25])  # full extent (2, 1, 0.5) in file (x, y, z)
    columns = {"x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],
               "f_dc_0": np.full(8, 0.2), "f_dc_1": np.full(8, 0.4), "f_dc_2": np.full(8, 0.6),
               "opacity": np.full(8, 8.0), "scale_0": np.full(8, math.log(0.01)),
               "scale_1": np.full(8, math.log(0.01)), "scale_2": np.full(8, math.log(0.01)),
               "rot_0": np.ones(8), "rot_1": np.zeros(8), "rot_2": np.zeros(8), "rot_3": np.zeros(8)}
    names = list(columns)
    header = ("ply\nformat binary_little_endian 1.0\nelement vertex 8\n"
              + "".join(f"property float {n}\n" for n in names) + "end_header\n").encode()
    path.write_bytes(header + np.column_stack([columns[n] for n in names]).astype("<f4").tobytes())


def _asset(tmp_path):
    raw, norm = tmp_path / "raw.ply", tmp_path / "norm.ply"
    _write_raw_3dgs(raw)
    normalize_gaussian_ply(str(raw), str(norm), anchor="center")
    return load_gaussian_asset(str(norm), size_m=4.0, category="vehicle")


def test_gaussian_scene_asset_is_passed_through_not_resampled(monkeypatch, tmp_path):
    NuRecRpcBoundary().install(monkeypatch)
    asset = _asset(tmp_path)
    pose = make_pose(np.eye(3), (3., 0., .5))
    renderer = NuRecRenderer(cameras=["front"], asset_directory=tmp_path)
    try:
        renderer.load_scene("scene")
        (track_id, world_pose), = renderer.scene_object_tracks((PlacedObject("car", asset, pose),))
        # The inserted PLY is the asset's own bytes, written verbatim, never re-sampled.
        written = list(tmp_path.glob("avsectester_asset_*.ply"))
        assert len(written) == 1 and written[0].read_bytes() == asset.ply
        assert decode_gaussian_ply(asset.ply).shape == (8, 14)
        # Placed at world_from_object composed with the asset's base-to-center lift.
        np.testing.assert_allclose(world_pose, pose @ asset.object_from_track)
    finally:
        renderer.close()


def test_gaussian_coverage_uses_recolored_copies(monkeypatch, tmp_path):
    NuRecRpcBoundary().install(monkeypatch)
    asset = _asset(tmp_path)
    placed = PlacedObject("car", asset, make_pose(np.eye(3), (3., 0., .5)))
    renderer = NuRecRenderer(cameras=["front"], asset_directory=tmp_path)
    try:
        renderer.load_scene("scene")
        coverage = renderer.render_object_coverage(np.eye(4), 0, "front", placed)
        # White minus black silhouette: a per-pixel coverage map in [0, 1] over the camera image.
        assert coverage.ndim == 2 and coverage.size > 0
        assert np.isfinite(coverage).all() and coverage.min() >= 0.0 and coverage.max() <= 1.0
        # The coverage probe writes exactly one white and one black recolored copy.
        assert len(list(tmp_path.glob("avsectester_asset_*.ply"))) == 2
    finally:
        renderer.close()
