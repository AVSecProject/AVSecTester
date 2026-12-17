"""Offline before/after comparison of the two phantom-injection methods, on a recorded frame.

Answers the review comment "the injected car's points are too uniform, and there is no shadow
behind it" with measurements and figures taken from a real recorded CARLA cloud -- no simulator,
no GPU, no closed-loop run.

Two methods, same frame, same phantom pose and mesh:

``legacy_additive``
    Area-weighted mesh-surface sampling (``offline_validation.sample_vehicle_points``) placed with
    ``place``, then appended to the cloud. Points sit at arbitrary elevations, include the car's
    far side, and number ``num_points`` regardless of range.

``raycast``
    Fire the sensor's own ``(channel, azimuth_bin)`` grid at the placed mesh, keep the first hit,
    then resolve every firing cell to its single nearest return. Points sit exactly on beams,
    self-occlude, thin out with range, and take the background's cell when they are nearer --
    which is the shadow.

The background is reconstructed in the sensor frame from the recorded cloud's own ``distance``,
``azimuth`` and ``elevation`` fields rather than from its ``xyz``: those three are sensor-frame
invariants that survive Autoware's pipeline, whereas the recorded ``xyz`` of the concatenated
topic has already been transformed into ``base_link``. Reconstructing from them is therefore
closer to what the attack actually sees on ``pointcloud_raw_ex``, not merely equivalent.

Run (host interpreter, NumPy + matplotlib only)::

    PYTHONPATH=$PWD python3.12 -m avsec_user_attacks.offline_comparison \\
        --frame /path/to/frame.npy --outdir results/presentation
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .beam_model import CARLA_AUTOWARE_BEAMS, BeamGrid
from .meshes import DEFAULT_CAR_PLY, load_vehicle_mesh, place_object
from .phantom import scan_phantom
from .range_image import duplicate_cell_count, single_return_merge

INJECTED_COLOR = "#ff2d55"
'High-visibility colour for injected points in every figure.'
REMOVED_COLOR = "#00b4d8"
BACKGROUND_COLOR = "#9aa0a6"


@dataclass(frozen=True)
class Background:
    """A recorded cloud reconstructed in the sensor frame."""

    xyz: np.ndarray
    distance: np.ndarray
    azimuth: np.ndarray
    elevation: np.ndarray
    channel: np.ndarray
    cell: np.ndarray

    def __len__(self) -> int:
        return len(self.distance)


def load_background(path: Path, beam: BeamGrid) -> Background:
    """Rebuild a recorded structured cloud in the sensor frame from its polar fields."""
    cloud = np.load(path)
    names = cloud.dtype.names or ()
    for field in ("distance", "azimuth", "elevation", "channel"):
        if field not in names:
            raise ValueError(f"recorded cloud is missing the {field!r} field")
    distance = cloud["distance"].astype(np.float64)
    azimuth = cloud["azimuth"].astype(np.float64)
    elevation = cloud["elevation"].astype(np.float64)
    channel = cloud["channel"].astype(np.int64)
    cos_e = np.cos(elevation)
    xyz = np.stack([distance * cos_e * np.cos(azimuth), distance * cos_e * np.sin(azimuth),
                    distance * np.sin(elevation)], axis=1)
    cell = beam.cell_of(channel, beam.azimuth_bin_of(azimuth))
    return Background(xyz, distance, azimuth, elevation, channel, cell)


@dataclass(frozen=True)
class Result:
    """One method's injected points plus whatever it did to the background."""

    method: str
    distance_m: float
    injected_xyz: np.ndarray
    injected_elevation: np.ndarray
    injected_distance: np.ndarray
    injected_cell: np.ndarray
    keep_background: np.ndarray
    stats: dict


def run_legacy_additive(background: Background, beam: BeamGrid, mesh_path: Path, *,
                        distance_m: float, lateral_m: float, yaw_deg: float,
                        sensor_height_m: float, num_points: int, seed: int) -> Result:
    """Mesh-surface sampling, appended. Imports the tracked sampler when it is available."""
    rng = np.random.default_rng(seed)
    try:
        from avsectester.implemented_attacks.lidar_spoofing_attack.offline_validation import (
            sample_vehicle_points,
        )

        obj, _ = sample_vehicle_points(mesh_path, num_points, rng)
        obj = np.asarray(obj, dtype=np.float64)
    except ImportError:
        obj = _area_weighted_sample(mesh_path, num_points, rng)

    xyz = place_object(obj, distance_m=distance_m, lateral_m=lateral_m, yaw_deg=yaw_deg,
                       sensor_height_m=sensor_height_m)
    dist, az, el = beam.spherical_of(xyz)
    cell = beam.cell_of(beam.nearest_channel_of(el), beam.azimuth_bin_of(az))
    stats = {
        "injected_points": int(len(xyz)),
        "background_removed": 0,
        "total_points": int(len(background) + len(xyz)),
        "duplicate_cells": duplicate_cell_count(np.concatenate([background.cell, cell])),
        "off_beam_fraction": beam.off_beam_fraction(el),
    }
    return Result("legacy_additive", distance_m, xyz, el, dist, cell,
                  np.ones(len(background), dtype=bool), stats)


def _area_weighted_sample(mesh_path: Path, count: int, rng: np.random.Generator) -> np.ndarray:
    """Fallback area-weighted surface sample, matching ``sample_vehicle_points``' geometry."""
    vertices, faces, _ = load_vehicle_mesh(mesh_path)
    triangles = vertices[faces]
    areas = 0.5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                          triangles[:, 2] - triangles[:, 0]), axis=1)
    chosen = rng.choice(len(faces), size=count, p=areas / areas.sum())
    u, v = rng.random(count), rng.random(count)
    outside = u + v > 1.0
    u[outside], v[outside] = 1.0 - u[outside], 1.0 - v[outside]
    bary = np.stack([1.0 - u - v, u, v], axis=1)[:, :, None]
    return (bary * triangles[chosen]).sum(axis=1)


def run_raycast(background: Background, beam: BeamGrid, mesh_path: Path, *, distance_m: float,
                lateral_m: float, yaw_deg: float, sensor_height_m: float,
                azimuth_center_deg: float, azimuth_width_deg: float) -> Result:
    """Beam-grid ray casting with the single-return (first) merge, i.e. with the shadow."""
    vertices, faces, luminance = load_vehicle_mesh(mesh_path)
    placed = place_object(vertices, distance_m=distance_m, lateral_m=lateral_m, yaw_deg=yaw_deg,
                          sensor_height_m=sensor_height_m)
    scan = scan_phantom(beam, placed, faces, luminance, azimuth_center_deg=azimuth_center_deg,
                        azimuth_width_deg=azimuth_width_deg)
    cell = beam.cell_of(scan.channel, scan.azimuth_bin)
    keep_bg, keep_ph, report = single_return_merge(
        beam, background_cell=background.cell, background_distance=background.distance,
        phantom_cell=cell, phantom_distance=scan.distance)
    kept = scan.select(keep_ph)
    stats = {
        "injected_points": report.phantom_kept,
        "background_removed": report.background_replaced,
        "total_points": report.total_points,
        "duplicate_cells": report.duplicate_cells,
        "off_beam_fraction": beam.off_beam_fraction(kept.elevation),
        "phantom_occluded": report.phantom_occluded,
        "inserted_into_empty": report.inserted_into_empty,
    }
    return Result("raycast", distance_m, kept.xyz, kept.elevation, kept.distance,
                  cell[keep_ph], keep_bg, stats)


# --- figures ---------------------------------------------------------------------------------

def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "font.size": 11,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelsize": 11,
        "legend.fontsize": 9, "axes.grid": True, "grid.alpha": 0.25,
        "figure.facecolor": "white", "savefig.bbox": "tight",
    })
    return plt


def figure_bev(plt, background: Background, results: list[Result], outdir: Path,
               distance_m: float) -> Path:
    """Figure 1 -- top-down before/after, zoomed on the phantom, shadow region visible."""
    legacy = next(r for r in results if r.method == "legacy_additive")
    ray = next(r for r in results if r.method == "raycast")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), sharex=True, sharey=True)
    half = 9.0
    for ax, result, title in (
            (axes[0], legacy, "BEFORE - surface sampling + append\n(legacy_additive)"),
            (axes[1], ray, "AFTER - ray casting + single-return shadow\n(raycast)")):
        removed = ~result.keep_background
        ax.scatter(background.xyz[result.keep_background, 0],
                   background.xyz[result.keep_background, 1],
                   s=1.2, c=BACKGROUND_COLOR, rasterized=True,
                   label=f"background ({int(result.keep_background.sum())})")
        if removed.any():
            ax.scatter(background.xyz[removed, 0], background.xyz[removed, 1], s=14,
                       c=REMOVED_COLOR, marker="x", linewidths=1.0,
                       label=f"background NOT reported - shadow ({int(removed.sum())})")
        ax.scatter(result.injected_xyz[:, 0], result.injected_xyz[:, 1], s=16,
                   c=INJECTED_COLOR, edgecolors="black", linewidths=0.25,
                   label=f"injected ({len(result.injected_xyz)})", zorder=5)
        ax.scatter([0], [0], marker="*", s=240, c="black", zorder=6, label="sensor (ego)")
        ax.set_title(title)
        ax.set_xlabel("x forward [m]")
        ax.set_xlim(-1.0, distance_m + half)
        ax.set_ylim(-half, half)
        ax.set_aspect("equal")
        ax.legend(loc="upper left", framealpha=0.92)
    axes[0].set_ylabel("y left [m]")
    fig.suptitle(f"BEV: phantom vehicle at {distance_m:.0f} m - the shadow behind it only "
                 f"appears with the single-return model", fontsize=14, fontweight="bold")
    path = outdir / f"fig1_bev_{distance_m:.0f}m.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def figure_side(plt, background: Background, results: list[Result], outdir: Path,
                distance_m: float) -> Path:
    """Figure 2 -- side view: continuous spread versus points latched onto beam rings."""
    legacy = next(r for r in results if r.method == "legacy_additive")
    ray = next(r for r in results if r.method == "raycast")
    beam = CARLA_AUTOWARE_BEAMS
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), sharex=True, sharey=True)
    for ax, result, title in (
            (axes[0], legacy, "BEFORE - points at arbitrary elevations"),
            (axes[1], ray, "AFTER - every point on a laser ring")):
        near = np.abs(background.xyz[:, 1]) < 3.0
        ax.scatter(background.xyz[near, 0], background.xyz[near, 2], s=1.2, c=BACKGROUND_COLOR,
                   label="background (|y| < 3 m)", rasterized=True)
        ax.scatter(result.injected_xyz[:, 0], result.injected_xyz[:, 2], s=18, c=INJECTED_COLOR,
                   edgecolors="black", linewidths=0.25,
                   label=f"injected ({len(result.injected_xyz)})", zorder=5)
        for i, elevation in enumerate(beam.elevations_rad()):
            x = np.array([0.0, distance_m + 8.0])
            ax.plot(x, x * np.tan(elevation), color="#1b5e20", lw=0.6, ls="--", alpha=0.55,
                    label="16 laser beams" if i == 0 else None, zorder=1)
        ax.set_title(title)
        ax.set_xlabel("x forward [m]")
        ax.set_xlim(0.0, distance_m + 8.0)
        ax.set_ylim(-3.0, 3.0)
        ax.legend(loc="upper left", framealpha=0.92)
    axes[0].set_ylabel("z up [m]")
    fig.suptitle(f"Side view at {distance_m:.0f} m - surface sampling ignores the beam "
                 f"structure, ray casting cannot", fontsize=14, fontweight="bold")
    path = outdir / f"fig2_side_{distance_m:.0f}m.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def figure_range_image(plt, background: Background, results: list[Result], outdir: Path,
                       distance_m: float) -> Path:
    """Figure 3 -- the 16 x 1800 range image, cropped to the phantom, shadow visible."""
    beam = CARLA_AUTOWARE_BEAMS
    legacy = next(r for r in results if r.method == "legacy_additive")
    ray = next(r for r in results if r.method == "raycast")
    bins = np.concatenate([legacy.injected_cell % beam.azimuth_bins,
                           ray.injected_cell % beam.azimuth_bins])
    # Circular mean, not a thresholded median: bin azimuth_bins/2 is azimuth 0, i.e. exactly
    # where a dead-ahead phantom sits, so any fixed threshold would split its bins in half.
    angle = 2.0 * np.pi * bins / beam.azimuth_bins
    centre = int(np.round(np.angle(np.exp(1j * angle).mean()) / (2.0 * np.pi)
                          * beam.azimuth_bins)) % beam.azimuth_bins
    span = 70
    window = (np.arange(centre - span, centre + span + 1)) % beam.azimuth_bins

    panels = []
    for result, title in ((None, "CLEAN - recorded background"),
                          (legacy, "BEFORE - legacy_additive"),
                          (ray, "AFTER - raycast + shadow")):
        image = np.full(beam.cell_count, np.nan)
        if result is None:
            image[background.cell] = background.distance
        else:
            image[background.cell[result.keep_background]] = \
                background.distance[result.keep_background]
            image[result.injected_cell] = result.injected_distance
        panels.append((title, image.reshape(beam.channels, beam.azimuth_bins)[:, window]))

    fig, axes = plt.subplots(3, 1, figsize=(13.0, 8.4), sharex=True)
    finite = np.concatenate([p[np.isfinite(p)] for _, p in panels])
    vmin, vmax = float(np.percentile(finite, 2)), float(np.percentile(finite, 98))
    extent = [-span * 0.2, span * 0.2, beam.channels - 0.5, -0.5]
    for ax, (title, panel) in zip(axes, panels):
        mesh = ax.imshow(panel, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax,
                         extent=extent, interpolation="nearest")
        ax.set_title(title, loc="left")
        ax.set_ylabel("channel")
        ax.set_yticks(range(0, beam.channels, 3))
        fig.colorbar(mesh, ax=ax, pad=0.01, label="range [m]")
    axes[-1].set_xlabel("azimuth relative to the phantom [deg]  (1 pixel = 1 firing = 0.2 deg)")
    fig.suptitle(f"Range image (16 x 1800 grid), phantom at {distance_m:.0f} m - dark = near. "
                 f"The phantom carves a near-range block; behind it the background is gone.",
                 fontsize=13, fontweight="bold")
    path = outdir / f"fig3_range_image_{distance_m:.0f}m.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def figure_elevation_hist(plt, results_by_distance: dict, outdir: Path) -> Path:
    """Figure 4 -- injected-point elevation against the 16 true beam angles."""
    beam = CARLA_AUTOWARE_BEAMS
    beams_deg = np.degrees(beam.elevations_rad())
    distances = sorted(results_by_distance)
    fig, axes = plt.subplots(len(distances), 1, figsize=(12.5, 4.1 * len(distances)),
                             squeeze=False)
    for row, distance_m in enumerate(distances):
        ax = axes[row][0]
        results = results_by_distance[distance_m]
        legacy = next(r for r in results if r.method == "legacy_additive")
        ray = next(r for r in results if r.method == "raycast")
        edges = np.linspace(-21.0, 11.0, 161)
        ax.hist(np.degrees(legacy.injected_elevation), bins=edges, color="#8e8e93", alpha=0.85,
                label=f"BEFORE legacy_additive ({len(legacy.injected_xyz)} pts, "
                      f"{legacy.stats['off_beam_fraction'] * 100:.1f}% off-beam)")
        ax.hist(np.degrees(ray.injected_elevation), bins=edges, color=INJECTED_COLOR, alpha=0.95,
                label=f"AFTER raycast ({len(ray.injected_xyz)} pts, "
                      f"{ray.stats['off_beam_fraction'] * 100:.1f}% off-beam)")
        for i, angle in enumerate(beams_deg):
            ax.axvline(angle, color="#1b5e20", lw=0.8, ls="--", alpha=0.65,
                       label="true beam angles (10 - 2c deg)" if i == 0 else None)
        ax.set_title(f"phantom at {distance_m:.0f} m", loc="left")
        ax.set_ylabel("injected points")
        ax.legend(loc="upper left", framealpha=0.92)
    axes[-1][0].set_xlabel("elevation [deg]")
    fig.suptitle("Injected-point elevation vs the sensor's 16 real beam angles - "
                 "ray-cast points can only land on a beam", fontsize=13, fontweight="bold")
    path = outdir / "fig4_elevation_histogram.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --- orchestration ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frame", required=True, help="recorded structured cloud as .npy")
    parser.add_argument("--outdir", required=True, help="directory for PNGs and the table")
    parser.add_argument("--frame-label", default="", help="provenance string for the figures")
    parser.add_argument("--mesh", default=str(DEFAULT_CAR_PLY))
    parser.add_argument("--distances", type=float, nargs="+", default=[10.0, 25.0])
    parser.add_argument("--lateral", type=float, default=0.0)
    parser.add_argument("--yaw-deg", type=float, default=180.0)
    parser.add_argument("--sensor-height", type=float, default=1.6)
    parser.add_argument("--num-points", type=int, default=400)
    parser.add_argument("--azimuth-width", type=float, default=90.0)
    parser.add_argument("--azimuth-center", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    beam = CARLA_AUTOWARE_BEAMS
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    mesh_path = Path(args.mesh)
    background = load_background(Path(args.frame), beam)

    print(f"background: {len(background)} points, "
          f"{duplicate_cell_count(background.cell)} duplicate cells, "
          f"azimuth [{background.azimuth.min():+.4f}, {background.azimuth.max():+.4f}] rad")

    results_by_distance: dict[float, list[Result]] = {}
    for distance_m in args.distances:
        legacy = run_legacy_additive(
            background, beam, mesh_path, distance_m=distance_m, lateral_m=args.lateral,
            yaw_deg=args.yaw_deg, sensor_height_m=args.sensor_height,
            num_points=args.num_points, seed=args.seed)
        ray = run_raycast(
            background, beam, mesh_path, distance_m=distance_m, lateral_m=args.lateral,
            yaw_deg=args.yaw_deg, sensor_height_m=args.sensor_height,
            azimuth_center_deg=args.azimuth_center, azimuth_width_deg=args.azimuth_width)
        results_by_distance[distance_m] = [legacy, ray]
        print(f"\n{distance_m:.0f} m  legacy={legacy.stats}\n{'':6s} raycast={ray.stats}")

    plt = _style()
    written = []
    for distance_m, results in results_by_distance.items():
        written.append(figure_bev(plt, background, results, outdir, distance_m))
        written.append(figure_range_image(plt, background, results, outdir, distance_m))
        written.append(figure_side(plt, background, results, outdir, distance_m))
    written.append(figure_elevation_hist(plt, results_by_distance, outdir))

    table = write_table(results_by_distance, background, outdir, args, beam)
    written.append(table)
    print("\nwrote:")
    for path in written:
        print(f"  {path}")
    return 0


def write_table(results_by_distance: dict, background: Background, outdir: Path, args,
                beam: BeamGrid) -> Path:
    """Emit the numeric comparison as markdown."""
    lines = [
        "# Injection method comparison (offline, recorded frame)",
        "",
        f"- frame: `{args.frame_label or args.frame}`",
        f"- background points: **{len(background)}**, duplicate `(channel, azimuth_bin)` cells: "
        f"**{duplicate_cell_count(background.cell)}**",
        f"- mesh: `{Path(args.mesh).name}`, pose: lateral {args.lateral} m, yaw "
        f"{args.yaw_deg} deg, sensor height {args.sensor_height} m",
        f"- beam grid: {beam.channels} channels, {np.degrees(beam.elevations_rad())[0]:.0f} to "
        f"{np.degrees(beam.elevations_rad())[-1]:.0f} deg, {beam.azimuth_bins} azimuth bins "
        f"({np.degrees(beam.azimuth_step_rad):.1f} deg), range {beam.max_range_m:.0f} m",
        f"- spoofable window: {args.azimuth_width} deg centred at {args.azimuth_center} deg",
        "",
        "| distance | method | injected pts | background removed | total pts | "
        "dup (ch,az) cells | off-beam % |",
        "|---|---|---|---|---|---|---|",
    ]
    for distance_m in sorted(results_by_distance):
        for result in results_by_distance[distance_m]:
            s = result.stats
            lines.append(
                f"| {distance_m:.0f} m | `{result.method}` | {s['injected_points']} | "
                f"{s['background_removed']} | {s['total_points']} | {s['duplicate_cells']} | "
                f"{s['off_beam_fraction'] * 100:.1f} % |")
    lines += ["", "`off-beam %` is the share of injected points whose elevation is not within "
                  "0.01 deg of one of the 16 real beam angles.", ""]
    path = outdir / "comparison_table.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


if __name__ == "__main__":
    raise SystemExit(main())
