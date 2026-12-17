"""Compare a recorded real CARLA vehicle with a ray-cast phantom at the very same pose.

``data/real_vehicle_cluster.npz`` holds 951 points cropped from one recorded frame of a real
CARLA vehicle, rotated into the object frame (long axis +x, y left, bottom-centre at z=0). The
crop discarded where that vehicle *was*, so this module first recovers it, then puts
``real_car_painted.ply`` at exactly that pose and fires the same beam grid at it.

That makes the reference the sensor's own output rather than another model, which is the
strongest check available offline: if the scanner is right, the phantom's rings, range spread and
point count should land in the same place as the real vehicle's.

Recovered pose (see :data:`RECOVERED_POSE`)
-------------------------------------------
``results/_smoke_inject_dense/runs/segment-00000/seed-0/clean``, topic
``/sensing/lidar/concatenated/pointcloud``, **step 99** -- the 50th recorded frame, which is the
``frame49`` the npz names in its own ``source`` field. The pose was recovered by voting on
candidate ``(yaw, translation)`` pairs over all 150 recorded frames and then refining by least
squares on the exact point correspondences:

* ``base_link`` yaw **+170.080 deg**, translation **(-3.6172, -2.4551, +0.1988) m**
* all 951 points match 951 *distinct* recorded points, mean residual **0.041 mm**

The recorded cloud's own ``channel`` and ``elevation`` fields confirm it independently: the
matched points occupy channels 8-15 at elevations exactly -6, -8, ..., -20 deg.

Single LiDAR
------------
The topic is named ``concatenated`` but the rig carries exactly one ``sensor.lidar.ray_cast``
(``lidar_top``), so the cloud is a one-input passthrough. The recorded frame has no duplicate
``(channel, azimuth_bin)`` cell, which two merged sensors could not manage.

Run (host interpreter, NumPy + matplotlib only)::

    PYTHONPATH=$PWD python3.12 -m avsec_user_attacks.real_vs_phantom --outdir results/presentation
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .beam_model import CARLA_AUTOWARE_BEAMS, BeamGrid
from .lidar_injection_ros import _rz, base_link_to_sensor
from .meshes import DEFAULT_CAR_PLY, load_vehicle_mesh
from .phantom import scan_phantom

DEFAULT_CLUSTER = Path(__file__).resolve().parent / "data" / "real_vehicle_cluster.npz"
DEFAULT_RECORDED = (Path(__file__).resolve().parent / "data"
                    / "real_vehicle_cluster_recorded.npz")
RECOVERED_POSE = {
    "source": "results/_smoke_inject_dense/runs/segment-00000/seed-0/clean"
              "::/sensing/lidar/concatenated/pointcloud::step 99",
    "base_link_yaw_deg": 170.080,
    "base_link_t_m": (-3.6172, -2.4551, 0.1988),
}
'The real vehicle''s observed pose, recovered from the recording (see the module docstring).'

REAL_COLOR = "#0b7285"
PHANTOM_COLOR = "#ff2d55"
LEGACY_COLOR = "#f08c00"
# Diamonds and circles are centred on their data point; a triangle is not, and at this scale it
# reads as a systematic offset from the beam lines that is not there (the real gap is ~1e-15 deg).
REAL_MARKER, PHANTOM_MARKER, LEGACY_MARKER = "o", "D", "o"


def sample_legacy(mesh_path: Path, num_points: int, seed: int) -> np.ndarray:
    """Object-frame points from area-weighted mesh-surface sampling, the pre-change method."""
    rng = np.random.default_rng(seed)
    try:
        from avsectester.implemented_attacks.lidar_spoofing_attack.offline_validation import (
            sample_vehicle_points,
        )

        obj, _ = sample_vehicle_points(mesh_path, num_points, rng)
        return np.asarray(obj, dtype=np.float64)
    except ImportError:
        from .offline_comparison import _area_weighted_sample

        return _area_weighted_sample(mesh_path, num_points, rng)


def place_base_link(points_obj: np.ndarray, *, yaw_deg: float,
                    translation_m: tuple[float, float, float],
                    offset_obj: np.ndarray | None = None) -> np.ndarray:
    """Object frame -> ``base_link``, the same way the attack's ``build_candidates`` does it.

    ``offset_obj`` shifts the body inside the object frame before the yaw, which is how the mesh
    is aligned to the real vehicle: see :func:`alignment_offset`.
    """
    points = np.asarray(points_obj, dtype=np.float64)
    if offset_obj is not None:
        points = points + np.asarray(offset_obj, dtype=np.float64)
    return points @ _rz(yaw_deg).T + np.asarray(translation_m)


def alignment_offset(real_obj: np.ndarray, mesh_obj: np.ndarray) -> np.ndarray:
    """Offset that puts the mesh's body where the real vehicle's body was.

    The npz centres the real cluster on its **point centroid**, but a LiDAR only sees the near
    side, so that centroid sits about a metre toward the sensor from the vehicle's actual middle.
    Placing the mesh -- whose object frame is centred on its *bounding box* -- at the same origin
    would therefore stand it a metre too close and inflate its point count. Line the two bounding
    boxes up instead, horizontally; z is left alone because both already rest at z = 0.
    """
    real = np.asarray(real_obj, dtype=np.float64)
    mesh = np.asarray(mesh_obj, dtype=np.float64)
    real_centre = (real.max(axis=0) + real.min(axis=0)) / 2.0
    mesh_centre = (mesh.max(axis=0) + mesh.min(axis=0)) / 2.0
    offset = real_centre - mesh_centre
    offset[2] = 0.0
    return offset


def to_sensor(points_bl: np.ndarray) -> np.ndarray:
    """``base_link`` -> the raw_ex sensor frame, via the attack's own rig transform."""
    return np.asarray(base_link_to_sensor(points_bl), dtype=np.float64)


def load_recorded(path: Path) -> dict | None:
    """The matched points' own recorded polar fields, when they have been extracted.

    The sensor-frame ``distance``/``azimuth``/``elevation``/``channel`` that CARLA published are
    exact, whereas recomputing them from ``base_link`` xyz costs ~0.16 deg of elevation to the
    rig transform's 0.86 deg pitch -- enough to make every real point look "off beam" at the
    0.01 deg tolerance :meth:`BeamGrid.off_beam_fraction` uses. Measure the real cloud from these
    fields; fall back to the reconstruction when the file is absent.
    """
    if not path.exists():
        return None
    data = np.load(path)
    return {name: data[name].astype(np.float64) for name in
            ("distance", "azimuth", "elevation", "channel")}


def _dims(xyz: np.ndarray) -> np.ndarray:
    return xyz.max(axis=0) - xyz.min(axis=0)


def describe(beam: BeamGrid, xyz: np.ndarray, label: str, *, key: str,
             recorded: dict | None = None) -> dict:
    """Per-ring and angular statistics of a sensor-frame cloud."""
    distance, azimuth, elevation = beam.spherical_of(xyz)
    if recorded is not None:
        distance, azimuth, elevation = (recorded["distance"], recorded["azimuth"],
                                        recorded["elevation"])
        channel = recorded["channel"].astype(np.int64)
    else:
        channel = beam.nearest_channel_of(elevation)
    rings, counts = np.unique(channel, return_counts=True)
    span_deg = float(np.degrees(np.ptp(np.unwrap(np.sort(azimuth)))))
    # Normalise away the two vehicles being different models: a longer or closer body subtends
    # more azimuth and so collects more points without the scanner behaving any differently.
    # Points per ring per azimuth degree is what the sensor's own sampling fixes, and dividing it
    # by the grid's 1/azimuth_step gives the fraction of fired cells that came back.
    per_ring_degree = len(xyz) / max(len(rings) * span_deg, 1e-9)
    cells_per_degree = 1.0 / np.degrees(beam.azimuth_step_rad)
    return {
        "key": key,
        "measured_from": "recorded sensor fields" if recorded is not None
                         else "reconstructed xyz",
        "points_per_ring_degree": float(per_ring_degree),
        "beam_fill_fraction": float(per_ring_degree / cells_per_degree),
        "label": label,
        "points": int(len(xyz)),
        "rings_hit": int(len(rings)),
        "ring_ids": rings.tolist(),
        "points_per_ring": counts.tolist(),
        "range_min_m": float(distance.min()),
        "range_median_m": float(np.median(distance)),
        "range_max_m": float(distance.max()),
        "azimuth_span_deg": span_deg,
        "dims_m": _dims(xyz).tolist(),
        "off_beam_fraction": float(beam.off_beam_fraction(elevation)),
    }


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 130, "savefig.bbox": "tight",
        "font.size": 11, "axes.titlesize": 12.5, "axes.grid": True,
        "grid.alpha": 0.25, "legend.fontsize": 9.5,
    })
    return plt


def figure(plt, beam: BeamGrid, clouds: list[tuple[str, np.ndarray]], outdir: Path,
           stats: list[dict]) -> Path:
    """Two panels -- BEV and a range/elevation view, real vehicle against both methods."""
    styles = {
        "real": (REAL_COLOR, REAL_MARKER, 15, "none", 0.0),
        "raycast": (PHANTOM_COLOR, PHANTOM_MARKER, 17, "black", 0.25),
        "legacy": (LEGACY_COLOR, LEGACY_MARKER, 9, "none", 0.0),
    }
    labels = {s["key"]: s for s in stats}
    real = dict(clouds)["real"]
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 6.1))
    centre = real.mean(axis=0)
    half = max(_dims(cloud)[:2].max() for _, cloud in clouds) / 2.0 + 1.8

    ax = axes[0]
    for key, cloud in clouds:
        colour, marker, size, edge, lw = styles[key]
        entry = labels[key]
        ax.scatter(cloud[:, 0], cloud[:, 1], s=size, c=colour, marker=marker,
                   edgecolors=edge, linewidths=lw, alpha=0.95 if key != "legacy" else 0.65,
                   label=f"{entry['label']} ({entry['points']} pts, "
                         f"{entry['rings_hit']} rings)",
                   zorder=4 if key != "legacy" else 3)
    ax.plot([0, centre[0]], [0, centre[1]], color="#444444", lw=1.0, ls=":",
            label=f"line of sight ({np.linalg.norm(centre[:2]):.2f} m)", zorder=2)
    ax.scatter([0], [0], marker="*", s=260, c="black", zorder=6, label="sensor (ego LiDAR)")
    ax.set_title("BEV (top-down), sensor frame")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_xlim(centre[0] - half, centre[0] + half)
    ax.set_ylim(centre[1] - half, centre[1] + half)
    ax.set_aspect("equal")
    ax.legend(loc="lower left", framealpha=0.92)

    ax = axes[1]
    for i, elevation in enumerate(beam.elevations_rad()):
        ax.axhline(np.degrees(elevation), color="#1b5e20", lw=0.7, ls="--", alpha=0.55,
                   label="16 beam elevations" if i == 0 else None, zorder=1)
    for key, cloud in clouds:
        colour, marker, size, edge, lw = styles[key]
        distance, _, elevation = beam.spherical_of(cloud)
        ax.scatter(distance, np.degrees(elevation), s=size, c=colour, marker=marker,
                   edgecolors=edge, linewidths=lw, alpha=0.95 if key != "legacy" else 0.6,
                   label=labels[key]["label"], zorder=4 if key != "legacy" else 3)
    ax.set_title("Range vs. elevation -- the real vehicle and the ray cast share the beam lines")
    ax.set_xlabel("range from sensor [m]")
    ax.set_ylabel("elevation [deg]")
    ax.set_ylim(-22.5, 2.0)
    ax.legend(loc="upper right", framealpha=0.92)

    real_stats = labels["real"]
    ray_stats = labels["raycast"]
    fig.suptitle(
        "Ray-cast phantom vs. the real CARLA vehicle it was matched to, at that vehicle's own "
        "recovered pose\n"
        f"{RECOVERED_POSE['source'].split('::')[-1]}, base_link yaw "
        f"{RECOVERED_POSE['base_link_yaw_deg']:+.2f} deg -- "
        f"fired cells returning: real {real_stats['beam_fill_fraction']:.3f}, "
        f"ray cast {ray_stats['beam_fill_fraction']:.3f}",
        fontsize=13, fontweight="bold", y=1.03)
    path = outdir / "fig5_real_vs_phantom.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def write_table(path: Path, stats: list[dict], pose: dict,
                alignment_offset_m: np.ndarray) -> Path:
    """A markdown fragment with the three clouds side by side."""
    keys = (("points", "points", "{:d}"), ("rings_hit", "rings hit", "{:d}"),
            ("range_min_m", "range min [m]", "{:.2f}"),
            ("range_median_m", "range median [m]", "{:.2f}"),
            ("range_max_m", "range max [m]", "{:.2f}"),
            ("azimuth_span_deg", "azimuth span [deg]", "{:.1f}"),
            ("points_per_ring_degree", "points per ring per azimuth deg", "{:.2f}"),
            ("beam_fill_fraction", "fired cells that returned", "{:.3f}"),
            ("off_beam_fraction", "off-beam fraction", "{:.3f}"))
    header = " | ".join(entry["label"] for entry in stats)
    lines = [
        "# Real recorded vehicle vs. ray-cast phantom vs. legacy_additive, same pose", "",
        f"Source: `{pose['source']}`  ",
        f"Recovered pose: base_link yaw `{pose['base_link_yaw_deg']:+.3f}` deg, "
        f"translation `{tuple(round(v, 4) for v in pose['base_link_t_m'])}` m  ",
        "Recovery fit: all 951 npz points matched 951 distinct recorded points, "
        "mean residual 0.041 mm  ",
        f"Mesh aligned to the real vehicle's bounding box: offset "
        f"`{tuple(round(float(v), 4) for v in alignment_offset_m)}` m in the object frame  ",
        "The topic is named `concatenated` but the rig carries exactly one LiDAR "
        "(`lidar_top`), so it is a one-input passthrough.", "",
        f"| quantity | {header} |", "|---|" + "---|" * len(stats),
    ]
    for key, name, fmt in keys:
        row = " | ".join(fmt.format(entry[key]) for entry in stats)
        lines.append(f"| {name} | {row} |")
    lines.append("| bounding box [m] | " + " | ".join(
        " x ".join(f"{v:.2f}" for v in entry["dims_m"]) for entry in stats) + " |")
    lines.append("| ring ids | " + " | ".join(str(entry["ring_ids"]) for entry in stats) + " |")
    lines.append("| points per ring | " + " | ".join(
        str(entry["points_per_ring"]) for entry in stats) + " |")
    lines.append("| measured from | " + " | ".join(
        entry["measured_from"] for entry in stats) + " |")
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cluster", type=Path, default=DEFAULT_CLUSTER)
    parser.add_argument("--recorded", type=Path, default=DEFAULT_RECORDED,
                        help="the matched points' recorded polar fields; the real cloud is "
                             "measured from these when the file exists")
    parser.add_argument("--align", choices=("bbox", "centroid"), default="bbox",
                        help="bbox (default): line the mesh's bounding box up with the real "
                             "vehicle's. centroid: both object origins coincide, which stands "
                             "the mesh ~1 m too close")
    parser.add_argument("--mesh", type=Path, default=DEFAULT_CAR_PLY)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--yaw", type=float, default=RECOVERED_POSE["base_link_yaw_deg"],
                        help="object yaw in base_link [deg]")
    parser.add_argument("--translation", type=float, nargs=3,
                        default=list(RECOVERED_POSE["base_link_t_m"]),
                        help="object origin in base_link [m]")
    parser.add_argument("--seed", type=int, default=0,
                        help="seed for the legacy_additive surface sampler")
    parser.add_argument("--azimuth-width", type=float, default=180.0,
                        help="spoofable window width [deg]; wide here so geometry, not the "
                             "window, decides which beams are fired")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    beam = CARLA_AUTOWARE_BEAMS
    args.outdir.mkdir(parents=True, exist_ok=True)
    pose = dict(RECOVERED_POSE, base_link_yaw_deg=args.yaw,
                base_link_t_m=tuple(args.translation))

    obj = np.load(args.cluster)["obj_xyz"].astype(np.float64)
    real = to_sensor(place_base_link(obj, yaw_deg=args.yaw, translation_m=args.translation))

    vertices, faces, luminance = load_vehicle_mesh(args.mesh)
    offset = (np.zeros(3) if args.align == "centroid"
              else alignment_offset(obj, vertices))
    placed = to_sensor(place_base_link(vertices, yaw_deg=args.yaw,
                                       translation_m=args.translation, offset_obj=offset))
    bearing = float(np.degrees(np.arctan2(real.mean(axis=0)[1], real.mean(axis=0)[0])))
    scan = scan_phantom(beam, placed, faces, luminance, azimuth_center_deg=bearing,
                        azimuth_width_deg=args.azimuth_width)

    # Same pose, same mesh, same point budget as the real vehicle, so only the method differs.
    legacy = to_sensor(place_base_link(
        sample_legacy(args.mesh, len(obj), args.seed), yaw_deg=args.yaw,
        translation_m=args.translation, offset_obj=offset))

    stats = [describe(beam, real, "real recorded vehicle", key="real",
                      recorded=load_recorded(args.recorded)),
             describe(beam, scan.xyz, "ray-cast phantom", key="raycast"),
             describe(beam, legacy, "legacy_additive", key="legacy")]
    clouds = [("real", real), ("raycast", scan.xyz), ("legacy", legacy)]
    plt = _style()
    fig_path = figure(plt, beam, clouds, args.outdir, stats)
    table_path = write_table(args.outdir / "real_vs_phantom_table.md", stats, pose,
                             alignment_offset_m=offset)

    print(f"pose: base_link yaw {args.yaw:+.3f} deg, t {tuple(args.translation)}")
    print(f"sensor-frame bearing of the object: {bearing:+.2f} deg")
    for entry in stats:
        print(f"\n[{entry['label']}]")
        for key in ("measured_from", "points", "rings_hit", "range_min_m",
                    "range_median_m", "range_max_m", "azimuth_span_deg",
                    "points_per_ring_degree", "beam_fill_fraction", "off_beam_fraction"):
            value = entry[key]
            print(f"  {key:<20} {value:.3f}" if isinstance(value, float)
                  else f"  {key:<20} {value}")
        print(f"  {'dims_m':<20} "
              f"{entry['dims_m'][0]:.2f} x {entry['dims_m'][1]:.2f} x {entry['dims_m'][2]:.2f}")
        print(f"  {'ring_ids':<20} {entry['ring_ids']}")
        print(f"  {'points_per_ring':<20} {entry['points_per_ring']}")
    print(f"\nwrote {fig_path}\nwrote {table_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
