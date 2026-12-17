"""Off-GPU tests for the beam grid, ray caster, phantom scan and single-return merge.

Runs with the host ``python3.12`` (NumPy only; no ROS, torch, trimesh or GPU)::

    PYTHONPATH=$PWD python3.12 avsec_user_attacks/tests/test_raycast_pipeline.py

Covers, in the order the pipeline runs:

1. the beam grid against the *measured* CARLA grid (elevation ``10 - 2c``, 0.2 deg azimuth);
2. the ray caster against an analytic plane, and the azimuth-bucket accelerator against the
   brute-force reference on the real 80172-triangle mesh;
3. the phantom scan: every return on a real beam, one return per cell, self-occlusion actually
   dropping the far side, and density falling with range;
4. the single-return merge: shadow, reverse occlusion, empty-cell insertion, and the invariant
   that no cell ever ends up with two returns.
"""
from __future__ import annotations

import sys
import time

import numpy as np

from avsec_user_attacks.beam_model import BeamGrid, CARLA_AUTOWARE_BEAMS
from avsec_user_attacks.meshes import DEFAULT_CAR_PLY, load_vehicle_mesh, place_object
from avsec_user_attacks.phantom import scan_phantom
from avsec_user_attacks.range_image import (
    duplicate_cell_count, single_return_merge, to_image,
)
from avsec_user_attacks.raycast import first_hit, first_hit_bruteforce

FAILURES: list[str] = []


def _check(name: str, condition: bool) -> None:
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {name}")
    if not condition:
        FAILURES.append(name)


# --- 1. beam grid ---------------------------------------------------------------------------

def test_beam_grid() -> None:
    print("\n=== beam grid vs measured CARLA grid ===")
    beam = CARLA_AUTOWARE_BEAMS
    elevations = np.degrees(beam.elevations_rad())
    _check("elevation(c) == 10 - 2c exactly",
           np.allclose(elevations, 10.0 - 2.0 * np.arange(16), atol=1e-12))
    _check("azimuth step == 0.2 deg", abs(np.degrees(beam.azimuth_step_rad) - 0.2) < 1e-12)
    _check("1800 bins x 16 channels == 28800 cells", beam.cell_count == 28800)
    _check("azimuths span [-180, 180)",
           abs(np.degrees(beam.azimuths_rad())[0] + 180.0) < 1e-9
           and np.degrees(beam.azimuths_rad())[-1] < 180.0)

    # Binning must be exact for angles already on the grid, and must wrap.
    bins = np.arange(beam.azimuth_bins)
    _check("azimuth_bin_of(azimuths) is the identity",
           np.array_equal(beam.azimuth_bin_of(beam.azimuths_rad()), bins))
    _check("azimuth_bin_of wraps +2pi", np.array_equal(
        beam.azimuth_bin_of(beam.azimuths_rad() + 2.0 * np.pi), bins))

    # directions() must invert through spherical_of().
    channel = np.repeat(np.arange(16), 7)
    azbin = np.tile(np.array([0, 100, 450, 900, 1350, 1799, 17]), 16)
    dirs = beam.directions(channel, azbin)
    _check("directions are unit length", np.allclose(np.linalg.norm(dirs, axis=1), 1.0))
    _, az, el = beam.spherical_of(dirs * 12.5)
    _check("directions round-trip to their own grid angles",
           np.array_equal(beam.azimuth_bin_of(az), azbin)
           and np.allclose(el, beam.elevations_rad()[channel], atol=1e-12))

    _check("off_beam_fraction == 0 for beam elevations",
           beam.off_beam_fraction(beam.elevations_rad()[channel]) == 0.0)
    scattered = np.radians(np.linspace(-19.0, 9.0, 501))
    _check("off_beam_fraction ~ 1 for continuous elevations",
           beam.off_beam_fraction(scattered) > 0.95)

    custom = BeamGrid.from_carla_blueprint(
        {"channels": 32, "upper_fov": 15.0, "lower_fov": -15.0,
         "points_per_second": 640000, "rotation_frequency": 10.0, "range": 50.0})
    _check("from_carla_blueprint derives bins = pps/rot/ch",
           custom.azimuth_bins == 2000 and custom.channels == 32)


# --- 2. ray caster --------------------------------------------------------------------------

def test_raycast_analytic() -> None:
    print("\n=== ray caster vs analytic geometry ===")
    # A vertical wall at x = 7, spanning y and z, as two triangles.
    verts = np.array([[7.0, -5.0, -5.0], [7.0, 5.0, -5.0], [7.0, 5.0, 5.0], [7.0, -5.0, 5.0]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    dirs = np.array([[1.0, 0.0, 0.0], [np.cos(np.radians(10)), np.sin(np.radians(10)), 0.0],
                     [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    distance, index = first_hit_bruteforce(dirs, verts, faces)
    _check("head-on ray hits the wall at exactly 7 m", abs(distance[0] - 7.0) < 1e-9)
    _check("10 deg ray hits at 7/cos(10 deg)",
           abs(distance[1] - 7.0 / np.cos(np.radians(10))) < 1e-9)
    _check("backward ray misses", not np.isfinite(distance[2]) and index[2] == -1)
    _check("parallel ray misses", not np.isfinite(distance[3]) and index[3] == -1)

    # Two parallel walls: only the nearer may be reported.
    far = verts.copy()
    far[:, 0] = 14.0
    both_v = np.vstack([verts, far])
    both_f = np.vstack([faces, faces + 4])
    distance, index = first_hit_bruteforce(np.array([[1.0, 0.0, 0.0]]), both_v, both_f)
    _check("first hit takes the NEAR wall, not the far one",
           abs(distance[0] - 7.0) < 1e-9 and index[0] in (0, 1))


def test_raycast_matches_reference() -> None:
    print("\n=== bucketed accelerator == brute-force reference (real mesh) ===")
    vertices, faces, _ = load_vehicle_mesh(DEFAULT_CAR_PLY)
    placed = place_object(vertices, distance_m=10.0, lateral_m=0.0, yaw_deg=180.0,
                          sensor_height_m=1.6)
    beam = CARLA_AUTOWARE_BEAMS
    channel = np.repeat(np.arange(4, 13), 60)
    azbin = np.tile(np.arange(1770, 1800) % 1800, 9 * 2)[:len(channel)]
    dirs = beam.directions(channel, azbin)

    start = time.monotonic()
    ref_d, ref_i = first_hit_bruteforce(dirs, placed, faces)
    ref_s = time.monotonic() - start
    start = time.monotonic()
    fast_d, fast_i = first_hit(dirs, placed, faces)
    fast_s = time.monotonic() - start

    _check("distances identical to the reference", np.allclose(ref_d, fast_d, equal_nan=True))
    agree = (ref_i == fast_i) | (ref_d == np.inf)
    _check("winning triangle identical where a hit exists", bool(agree.all()))
    print(f"      {len(dirs)} rays x {len(faces)} tris: reference {ref_s:.2f}s, "
          f"bucketed {fast_s:.2f}s ({ref_s / max(fast_s, 1e-9):.1f}x)")
    _check("accelerator is not slower than the reference", fast_s <= ref_s)


# --- 3. phantom scan ------------------------------------------------------------------------

def _scan_at(distance_m: float, mesh: tuple) -> tuple:
    vertices, faces, luminance = mesh
    placed = place_object(vertices, distance_m=distance_m, lateral_m=0.0, yaw_deg=180.0,
                          sensor_height_m=1.6)
    return scan_phantom(CARLA_AUTOWARE_BEAMS, placed, faces, luminance,
                        azimuth_center_deg=0.0, azimuth_width_deg=90.0), placed


def test_phantom_scan() -> None:
    print("\n=== phantom scan: rings, self-occlusion, range falloff ===")
    beam = CARLA_AUTOWARE_BEAMS
    mesh = load_vehicle_mesh(DEFAULT_CAR_PLY)
    scan10, placed10 = _scan_at(10.0, mesh)
    scan25, _ = _scan_at(25.0, mesh)

    _check("scan at 10 m returns points", len(scan10) > 0)
    _check("every return sits exactly on a beam",
           beam.off_beam_fraction(scan10.elevation) == 0.0)
    _check("elevation equals the firing beam's elevation",
           np.allclose(scan10.elevation, beam.elevations_rad()[scan10.channel], atol=1e-12))
    _check("azimuth equals the firing bin's azimuth",
           np.allclose(scan10.azimuth, beam.azimuths_rad()[scan10.azimuth_bin], atol=1e-12))
    _check("xyz == direction * distance",
           np.allclose(scan10.xyz,
                       beam.directions(scan10.channel, scan10.azimuth_bin)
                       * scan10.distance[:, None], atol=1e-9))

    cells = beam.cell_of(scan10.channel, scan10.azimuth_bin)
    _check("one return per firing cell (no duplicates)", duplicate_cell_count(cells) == 0)

    # Self-occlusion: no return may be further than the mesh's own far side along its ray.
    front = placed10[:, 0].min()
    _check("no return comes from behind the car's near face",
           float(scan10.distance.min()) >= front - 1.0)
    # A surface sample would cover the full depth of the mesh; a first-hit scan covers much less.
    mesh_ranges = np.linalg.norm(placed10, axis=1)
    depth_mesh = float(mesh_ranges.max() - mesh_ranges.min())
    depth_scan = float(scan10.distance.max() - scan10.distance.min())
    _check(f"scan depth {depth_scan:.2f} m < mesh depth {depth_mesh:.2f} m (far side dropped)",
           depth_scan < depth_mesh)

    _check(f"density falls with range: {len(scan10)} pts at 10 m > {len(scan25)} at 25 m",
           len(scan25) < len(scan10))
    _check("all returns inside the +-45 deg spoofable window",
           bool(np.all(np.abs(scan10.azimuth) <= np.radians(45.0) + 1e-9)))
    _check("luminance carried from the mesh in ~[0, 1]",
           float(scan10.luminance.min()) >= 0.0 and float(scan10.luminance.max()) <= 1.0
           and scan10.luminance.max() > scan10.luminance.min())

    moved = scan10.with_distance(scan10.distance + 0.25)
    _check("with_distance keeps the firing cell exactly",
           np.array_equal(moved.channel, scan10.channel)
           and np.array_equal(moved.azimuth_bin, scan10.azimuth_bin)
           and np.allclose(moved.azimuth, scan10.azimuth, atol=1e-12))
    _check("with_distance moves strictly along the ray",
           np.allclose(np.linalg.norm(moved.xyz, axis=1), scan10.distance + 0.25, atol=1e-9))


# --- 4. single-return merge -----------------------------------------------------------------

def test_merge() -> None:
    print("\n=== single-return merge: shadow and occlusion ===")
    beam = BeamGrid(channels=2, upper_fov_deg=0.0, lower_fov_deg=-2.0, azimuth_bins=8,
                    max_range_m=100.0)
    bg_cell = np.array([0, 1, 2, 3, 8, 9])
    bg_dist = np.array([20.0, 20.0, 20.0, 20.0, 20.0, 20.0])
    #                   nearer  nearer  further  (empty cell 4)  nearer
    ph_cell = np.array([0, 1, 2, 4, 9])
    ph_dist = np.array([10.0, 10.0, 30.0, 10.0, 10.0])

    keep_bg, keep_ph, report = single_return_merge(
        beam, background_cell=bg_cell, background_distance=bg_dist,
        phantom_cell=ph_cell, phantom_distance=ph_dist)

    _check("nearer phantom replaces the background (shadow)",
           not keep_bg[0] and not keep_bg[1] and keep_ph[0] and keep_ph[1])
    _check("further phantom is occluded by the real return",
           keep_bg[2] and not keep_ph[2])
    _check("phantom in an empty cell is inserted", keep_ph[3])
    _check("untouched background survives", keep_bg[3])
    _check("report: 3 background replaced", report.background_replaced == 3)
    _check("report: 1 phantom occluded", report.phantom_occluded == 1)
    _check("report: 1 inserted into an empty cell", report.inserted_into_empty == 1)
    _check("report: no cell holds two returns", report.duplicate_cells == 0)
    _check("report: total == kept background + kept phantom",
           report.total_points == int(keep_bg.sum() + keep_ph.sum()))

    # Duplicate phantom returns in one cell: only the nearest survives.
    keep_bg2, keep_ph2, report2 = single_return_merge(
        beam, background_cell=np.zeros(0, np.int64), background_distance=np.zeros(0),
        phantom_cell=np.array([5, 5, 5]), phantom_distance=np.array([9.0, 4.0, 7.0]))
    _check("duplicate phantom cell keeps only the nearest",
           report2.phantom_kept == 1 and bool(keep_ph2[1]))

    image = to_image(beam, bg_cell, bg_dist)
    _check("to_image shape is (channels, azimuth_bins)", image.shape == (2, 8))
    _check("to_image places values at their cells",
           image[0, 0] == 20.0 and image[1, 0] == 20.0 and np.isnan(image[0, 4]))


def test_real_vehicle_pose() -> None:
    """The pose recovered for the real recorded vehicle must put it back on its own beams.

    This is the regression that protects the recovery: ``RECOVERED_POSE`` was fitted against the
    recording, and the recording's own ``elevation`` field is the independent check. If the pose,
    the rig transform or the beam grid drifts, the real vehicle's points stop landing on beam
    elevations and this fails.
    """
    from avsec_user_attacks.beam_model import CARLA_AUTOWARE_BEAMS
    from avsec_user_attacks.real_vs_phantom import (
        DEFAULT_CLUSTER, DEFAULT_RECORDED, RECOVERED_POSE, alignment_offset, load_recorded,
        place_base_link, to_sensor,
    )

    recorded = load_recorded(DEFAULT_RECORDED)
    if recorded is None:
        print("  [SKIP] recorded polar fields are not present")
        return
    beam = CARLA_AUTOWARE_BEAMS
    obj = np.load(DEFAULT_CLUSTER)["obj_xyz"].astype(np.float64)
    _check("recorded real vehicle has one entry per cluster point",
           len(recorded["distance"]) == len(obj) == 951)
    _check("every recorded point sits on a beam elevation",
           beam.off_beam_fraction(recorded["elevation"]) == 0.0)
    _check("recorded channels are the grid's own",
           set(recorded["channel"].astype(int)) <= set(range(beam.channels)))

    # The actual pose test: push the object-frame cluster back through the recovered pose and
    # the rig transform, and it must reproduce the ranges CARLA published. The elevations come
    # back ~0.4 deg off because the rig carries a 0.86 deg pitch that a yaw-only placement cannot
    # undo, which is exactly why the real cloud is measured from the recorded fields.
    yaw = RECOVERED_POSE["base_link_yaw_deg"]
    placed = to_sensor(place_base_link(obj, yaw_deg=yaw,
                                       translation_m=RECOVERED_POSE["base_link_t_m"]))
    error = np.abs(beam.spherical_of(placed)[0] - recorded["distance"])
    _check(f"recovered pose reproduces the recorded ranges (max {error.max() * 100:.2f} cm)",
           error.max() < 0.02)

    # Worst-case error separates the fit from a wrong yaw far better than the median does: a yaw
    # error pivots the body, so points near the centre barely move while the ends swing. Without
    # this the first check would pass for any pose that merely puts the body in the right place.
    wrong = to_sensor(place_base_link(obj, yaw_deg=yaw + 10.0,
                                      translation_m=RECOVERED_POSE["base_link_t_m"]))
    wrong_error = np.abs(beam.spherical_of(wrong)[0] - recorded["distance"])
    _check(f"a 10 deg yaw error is clearly worse ({wrong_error.max() * 100:.1f} cm "
           f"vs {error.max() * 100:.2f} cm)",
           wrong_error.max() > 0.10 and wrong_error.max() > 10.0 * error.max())

    # The mesh must be aligned by bounding box, not centroid: a LiDAR sees only the near side,
    # so the cluster's centroid sits well toward the sensor from the body's middle.
    vertices, _, _ = load_vehicle_mesh(DEFAULT_CAR_PLY)
    offset = alignment_offset(obj, vertices)
    _check("bbox alignment shifts the mesh by about a metre along the body",
           0.5 < float(offset[0]) < 1.5 and offset[2] == 0.0)


def main() -> int:
    test_beam_grid()
    test_raycast_analytic()
    test_raycast_matches_reference()
    test_phantom_scan()
    test_merge()
    test_real_vehicle_pose()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED:")
        for name in FAILURES:
            print(f"  - {name}")
        return 1
    print("All raycast-pipeline checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
