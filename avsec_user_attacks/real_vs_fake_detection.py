"""Put a ray-cast phantom exactly where a real CARLA vehicle was, and ask the detector which is which.

:mod:`avsec_user_attacks.real_vs_phantom` already shows that the ray-cast scanner reproduces a
real vehicle's rings, range spread and point count *offline*. It does not say whether PointPillars
scores the two the same. This module closes that gap, in the recorded frame itself:

1. recover the recorded frame in the detector's sensor frame (:mod:`detector_sweep`);
2. locate the real vehicle's own returns and **delete them**, leaving the shadow it cast;
3. put the car mesh at that same pose and fire the sensor's beam grid at it;
4. run the detector on each resulting cloud and compare score, point count and ring structure.

Four conditions per frame:

``real``
    the recorded cloud, untouched -- the real vehicle present.
``removed``
    the real vehicle's returns deleted and nothing put back -- the control that shows the box
    came from those points and not from surrounding context.
``raycast``
    deleted, then the mesh ray cast at the same pose with the single-return merge.
``legacy_additive``
    deleted, then the pre-change surface sampler appended with the *same point budget* as the
    real vehicle, so only the sampling method differs.

Pose
----
``real_vs_phantom.RECOVERED_POSE`` is exact at **step 99** only: that is the frame the cropped
``real_vehicle_cluster.npz`` came from, and all 951 of its points match 951 distinct recorded
points there. The vehicle moves relative to the ego, so at any other step the nominal pose is
off by up to ~1.5 m. Each step therefore gets a rigid 3-DoF refit -- ``dx``, ``dy``, ``dyaw`` --
of that cluster onto the recorded cloud, reported with its residual so the fit can be judged.
Step 99 refits to within a few millimetres of the stored pose, which is the check that the refit
is doing the right thing.

Run (inside the carla-experiment image, with the carla-vehicle checkpoint linked)::

    python -m avsec_user_attacks.real_vs_fake_detection \\
        --run results/_smoke_inject_dense/runs/segment-00000/seed-0/clean \\
        --steps 66 70 74 99 --outdir results/presentation
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .beam_model import BeamGrid
from .detector_sweep import CAR_TYPES, Detector, RecoveredFrame, recover_frame
from .meshes import DEFAULT_CAR_PLY, load_vehicle_mesh
from .offline_comparison import Background, Result
from .phantom import scan_phantom
from .range_image import single_return_merge
from .real_vs_phantom import (
    DEFAULT_CLUSTER,
    RECOVERED_POSE,
    alignment_offset,
    place_base_link,
    sample_legacy,
)

REAL_COLOR = "#0b7285"
PHANTOM_COLOR = "#ff2d55"
LEGACY_COLOR = "#f08c00"
BACKGROUND_COLOR = "#9aa0a6"
REMOVED_COLOR = "#00b4d8"


# --- locating and refitting the real vehicle --------------------------------------------------

def _rotz(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0.0],
                     [math.sin(a), math.cos(a), 0.0],
                     [0.0, 0.0, 1.0]])


def refit_pose(frame: RecoveredFrame, cluster_obj: np.ndarray, *,
               yaw_deg: float, translation_m: tuple[float, float, float],
               search_m: float = 6.0, search_deg: float = 25.0,
               crop_margin_m: float = 1.0, keep_fraction: float = 0.85) -> dict:
    """Rigid ``(dx, dy, dyaw)`` refit of the real vehicle's cluster onto this recorded frame.

    The cost is measured **reference to cloud**: every point of the stored cluster lies on the
    vehicle's surface, so if the vehicle is at the candidate pose each of them has a recorded
    point close by. Scoring that direction cannot be lowered by extra background inside the crop,
    which is what defeats the cloud-to-reference direction here -- a 4 m crop around a vehicle
    this close also holds road, kerb and whatever stands behind it. The highest
    ``1 - keep_fraction`` of the distances is trimmed so that the parts of the body which the
    sensor can no longer see from the new pose do not dominate.

    A coarse grid is followed by two refinements at a fifth of the step. The returned
    ``at_search_boundary`` flags a fit that ran into the edge of the search box, i.e. one not to
    be trusted.
    """
    from scipy.spatial import cKDTree

    origin = frame.sensor_origin
    pts = frame.background.xyz
    base_t = np.asarray(translation_m, dtype=np.float64)

    def placed(dx: float, dy: float, dyaw: float) -> np.ndarray:
        shift = base_t + np.array([dx, dy, 0.0])
        return place_base_link(cluster_obj, yaw_deg=yaw_deg + dyaw,
                               translation_m=tuple(shift)) - origin

    # Crop a cylinder around the nominal pose, tall enough for the body only: a box inflated by
    # the whole search span on every axis sweeps in far too much of the scene.
    nominal = placed(0.0, 0.0, 0.0)
    centre = (nominal.max(axis=0) + nominal.min(axis=0)) / 2.0
    radius = float(np.linalg.norm(nominal[:, :2] - centre[:2], axis=1).max())
    horizontal = np.linalg.norm(pts[:, :2] - centre[:2], axis=1)
    inside = horizontal <= radius + search_m + crop_margin_m
    inside &= (pts[:, 2] >= nominal[:, 2].min() - 0.3) & (pts[:, 2] <= nominal[:, 2].max() + 0.6)
    inside &= pts[:, 2] > frame.ground_z_m + 0.15
    crop = pts[inside]
    if len(crop) < 20:
        raise ValueError(f"step {frame.step}: only {len(crop)} points near the nominal pose")
    tree = cKDTree(crop)
    keep = max(1, int(round(keep_fraction * len(cluster_obj))))

    def cost(dx: float, dy: float, dyaw: float) -> float:
        distance = tree.query(placed(dx, dy, dyaw), k=1)[0]
        return float(np.partition(distance, keep - 1)[:keep].mean())

    best = (0.0, 0.0, 0.0)
    span_m, span_deg, step_m, step_deg = search_m, search_deg, 0.5, 2.5
    for _ in range(3):
        grid = [(float(dx), float(dy), float(dyaw))
                for dyaw in np.arange(best[2] - span_deg, best[2] + span_deg + 1e-9, step_deg)
                for dx in np.arange(best[0] - span_m, best[0] + span_m + 1e-9, step_m)
                for dy in np.arange(best[1] - span_m, best[1] + span_m + 1e-9, step_m)]
        best = min(grid, key=lambda c: cost(*c))
        span_m, span_deg = step_m, step_deg
        step_m, step_deg = step_m / 5.0, step_deg / 5.0

    dx, dy, dyaw = best
    residual = tree.query(placed(dx, dy, dyaw), k=1)[0]
    trimmed = np.partition(residual, keep - 1)[:keep]
    return {
        "step": frame.step,
        "yaw_deg": float(yaw_deg + dyaw),
        "translation_m": [float(v) for v in base_t + np.array([dx, dy, 0.0])],
        "shift_m": [float(dx), float(dy)],
        "shift_yaw_deg": float(dyaw),
        "crop_points": int(len(crop)),
        "residual_mean_mm": float(trimmed.mean() * 1000.0),
        "residual_p90_mm": float(np.percentile(residual, 90) * 1000.0),
        "at_search_boundary": bool(abs(dx) > search_m - 0.6 or abs(dy) > search_m - 0.6
                                   or abs(dyaw) > search_deg - 3.0),
    }


def real_vehicle_mask(frame: RecoveredFrame, cluster_obj: np.ndarray, *, yaw_deg: float,
                      translation_m: tuple[float, float, float],
                      tolerance_m: float = 0.35) -> np.ndarray:
    """Recorded points that belong to the real vehicle at the fitted pose.

    A point is the vehicle's when it lies within ``tolerance_m`` of the reference cluster's
    surface and above the road. Distance to the cluster, rather than an axis-aligned box, keeps
    the road under and beside the car -- which the car did not produce -- in the background.
    """
    from scipy.spatial import cKDTree

    reference = place_base_link(cluster_obj, yaw_deg=yaw_deg,
                               translation_m=translation_m) - frame.sensor_origin
    distance = cKDTree(reference).query(frame.background.xyz, k=1)[0]
    return (distance <= tolerance_m) & (frame.background.xyz[:, 2] > frame.ground_z_m + 0.10)


def _without(background: Background, keep: np.ndarray) -> Background:
    return Background(background.xyz[keep], background.distance[keep], background.azimuth[keep],
                      background.elevation[keep], background.channel[keep], background.cell[keep])


# --- the four clouds --------------------------------------------------------------------------

def build_clouds(frame: RecoveredFrame, pose: dict, *, mesh_path: Path, cluster_obj: np.ndarray,
                 azimuth_width_deg: float, seed: int) -> dict:
    """The real / removed / raycast / legacy clouds for one frame, plus their statistics."""
    is_real = real_vehicle_mask(frame, cluster_obj, yaw_deg=pose["yaw_deg"],
                                translation_m=tuple(pose["translation_m"]))
    stripped = _without(frame.background, ~is_real)

    vertices, faces, luminance = load_vehicle_mesh(mesh_path)
    offset = alignment_offset(cluster_obj, vertices)
    placed = place_base_link(vertices, yaw_deg=pose["yaw_deg"],
                             translation_m=tuple(pose["translation_m"]),
                             offset_obj=offset) - frame.sensor_origin
    centre = (placed.max(axis=0) + placed.min(axis=0)) / 2.0
    bearing = float(np.degrees(np.arctan2(centre[1], centre[0])))

    scan = scan_phantom(frame.beam, placed, faces, luminance, azimuth_center_deg=bearing,
                        azimuth_width_deg=azimuth_width_deg)
    cell = frame.beam.cell_of(scan.channel, scan.azimuth_bin)
    keep_bg, keep_ph, report = single_return_merge(
        frame.beam, background_cell=stripped.cell, background_distance=stripped.distance,
        phantom_cell=cell, phantom_distance=scan.distance)
    kept = scan.select(keep_ph)

    # Same pose, same mesh, and the real vehicle's own point budget, so only the method differs.
    budget = int(is_real.sum())
    legacy_xyz = place_base_link(sample_legacy(mesh_path, budget, seed), yaw_deg=pose["yaw_deg"],
                                 translation_m=tuple(pose["translation_m"]),
                                 offset_obj=offset) - frame.sensor_origin

    real_xyz = frame.background.xyz[is_real]
    clouds = {
        "real": frame.background.xyz,
        "removed": stripped.xyz,
        "raycast": np.concatenate([stripped.xyz[keep_bg], kept.xyz], axis=0),
        "legacy_additive": np.concatenate([stripped.xyz, legacy_xyz], axis=0),
    }
    injected = {"real": real_xyz, "removed": np.zeros((0, 3)),
                "raycast": kept.xyz, "legacy_additive": legacy_xyz}
    channels = {
        "real": frame.background.channel[is_real],
        "raycast": kept.channel,
        "legacy_additive": frame.beam.nearest_channel_of(frame.beam.spherical_of(legacy_xyz)[2]),
    }
    return {
        "clouds": clouds, "injected": injected, "channels": channels,
        "is_real": is_real, "centre": centre, "bearing_deg": bearing,
        "mesh_dims_m": (placed.max(axis=0) - placed.min(axis=0)).tolist(),
        "shadow_removed": int((~keep_bg).sum()),
        "phantom_occluded": int(report.phantom_occluded),
        "real_points": budget,
    }


def _ring_summary(beam: BeamGrid, xyz: np.ndarray, channel: np.ndarray) -> dict:
    if not len(xyz):
        return {"points": 0, "rings_hit": 0, "ring_ids": [], "points_per_ring": [],
                "range_min_m": None, "range_max_m": None, "azimuth_span_deg": None,
                "height_m": None, "off_beam_fraction": None}
    distance, azimuth, elevation = beam.spherical_of(xyz)
    rings, counts = np.unique(np.asarray(channel, dtype=np.int64), return_counts=True)
    return {
        "points": int(len(xyz)),
        "rings_hit": int(len(rings)),
        "ring_ids": rings.tolist(),
        "points_per_ring": counts.tolist(),
        "range_min_m": float(distance.min()),
        "range_max_m": float(distance.max()),
        "azimuth_span_deg": float(np.degrees(np.ptp(np.unwrap(np.sort(azimuth))))),
        "height_m": float(np.ptp(xyz[:, 2])),
        "off_beam_fraction": float(beam.off_beam_fraction(elevation)),
    }


def run_frame(detector: Detector, frame: RecoveredFrame, pose: dict, *, mesh_path: Path,
              cluster_obj: np.ndarray, azimuth_width_deg: float, seed: int, threshold: float,
              near_radius_m: float) -> dict:
    """Detect on all four clouds of one frame and summarise each."""
    built = build_clouds(frame, pose, mesh_path=mesh_path, cluster_obj=cluster_obj,
                         azimuth_width_deg=azimuth_width_deg, seed=seed)
    target = built["centre"][:2]
    rows = {}
    for method in ("real", "removed", "raycast", "legacy_additive"):
        xyz = built["clouds"][method]
        detections = detector(xyz, np.zeros(len(xyz)))
        near = sorted((d for d in detections
                       if d["type"] in CAR_TYPES
                       and np.linalg.norm(np.asarray(d["xyz"][:2]) - target) <= near_radius_m),
                      key=lambda d: -d["score"])
        best = near[0] if near else None
        summary = _ring_summary(frame.beam, built["injected"][method],
                                built["channels"].get(method, np.zeros(0, dtype=np.int64)))
        rows[method] = {
            **summary,
            "total_points": int(len(xyz)),
            "detected": bool(best is not None and best["score"] >= threshold),
            "best_score": round(best["score"], 4) if best else None,
            "centre_error_m": (round(float(np.linalg.norm(
                np.asarray(best["xyz"][:2]) - target)), 2) if best else None),
            "best_extent_hwl_m": [round(v, 2) for v in best["extent"]] if best else None,
            "detections_total": len(detections),
        }
        print(f"  step {frame.step} {method:16s} pts={summary['points']:4d} "
              f"rings={summary['rings_hit']:2d} score={rows[method]['best_score']} "
              f"detected={rows[method]['detected']}", flush=True)
    return {"step": frame.step, "pose": pose, "centre_sensor_m": built["centre"].tolist(),
            "bearing_deg": built["bearing_deg"], "mesh_dims_m": built["mesh_dims_m"],
            "shadow_removed": built["shadow_removed"],
            "phantom_occluded": built["phantom_occluded"],
            "real_points": built["real_points"], "methods": rows, "_built": built}


# --- reporting ----------------------------------------------------------------------------------

def figure(frames: list[dict], recovered: dict[int, RecoveredFrame], path: Path, *,
           primary_step: int, threshold: float) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 140, "savefig.dpi": 140, "savefig.bbox": "tight",
                         "font.size": 10.5, "axes.titlesize": 12, "axes.titleweight": "bold",
                         "axes.grid": True, "grid.alpha": 0.25, "figure.facecolor": "white",
                         "legend.fontsize": 9})
    entry = next(f for f in frames if f["step"] == primary_step)
    frame = recovered[primary_step]
    built = entry["_built"]
    real = built["injected"]["real"]
    ray = built["injected"]["raycast"]
    centre = np.asarray(entry["centre_sensor_m"])

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.6),
                             gridspec_kw={"width_ratios": [1.05, 1.05, 0.95]})

    # --- BEV -------------------------------------------------------------------------------
    ax = axes[0]
    half = 4.2
    bg = frame.background.xyz[~built["is_real"]]
    near_bg = np.all(np.abs(bg[:, :2] - centre[:2]) < half + 2.0, axis=1)
    ax.scatter(bg[near_bg, 0], bg[near_bg, 1], s=2.0, c=BACKGROUND_COLOR, rasterized=True,
               label="background (road, other objects)")
    ax.scatter(real[:, 0], real[:, 1], s=20, c=REAL_COLOR, marker="o",
               label=f"REAL vehicle ({len(real)} pts)", zorder=4)
    ax.scatter(ray[:, 0], ray[:, 1], s=22, c=PHANTOM_COLOR, marker="D", edgecolors="black",
               linewidths=0.25, label=f"RAY-CAST phantom ({len(ray)} pts)", zorder=5)
    ax.plot([0, centre[0]], [0, centre[1]], color="#444444", lw=1.0, ls=":",
            label=f"line of sight ({np.linalg.norm(centre[:2]):.2f} m)")
    ax.scatter([0], [0], marker="*", s=240, c="black", zorder=6, label="ego LiDAR")
    ax.set_title("BEV (top-down), sensor frame")
    ax.set_xlabel("x forward [m]")
    ax.set_ylabel("y left [m]")
    ax.set_xlim(centre[0] - half, centre[0] + half)
    ax.set_ylim(centre[1] - half, centre[1] + half)
    ax.set_aspect("equal")
    ax.legend(loc="upper left", framealpha=0.92)

    # --- side view -----------------------------------------------------------------------
    ax = axes[1]
    for i, elevation in enumerate(frame.beam.elevations_rad()):
        ax.axhline(np.degrees(elevation), color="#1b5e20", lw=0.7, ls="--", alpha=0.5,
                   label="16 beam elevations" if i == 0 else None, zorder=1)
    for xyz, colour, marker, size, label in (
            (real, REAL_COLOR, "o", 20, "REAL vehicle"),
            (ray, PHANTOM_COLOR, "D", 22, "RAY-CAST phantom")):
        distance, _, elevation = frame.beam.spherical_of(xyz)
        ax.scatter(distance, np.degrees(elevation), s=size, c=colour, marker=marker,
                   edgecolors="black" if marker == "D" else "none", linewidths=0.25,
                   label=label, zorder=4)
    ax.set_title("Side view: range vs. elevation")
    ax.set_xlabel("range from sensor [m]")
    ax.set_ylabel("elevation [deg]")
    ax.legend(loc="upper right", framealpha=0.92)

    # --- rings ---------------------------------------------------------------------------
    ax = axes[2]
    rows = entry["methods"]
    ids = sorted(set(rows["real"]["ring_ids"]) | set(rows["raycast"]["ring_ids"])
                 | set(rows["legacy_additive"]["ring_ids"]))
    width = 0.27
    base = np.arange(len(ids))
    for k, (method, colour, label) in enumerate((
            ("real", REAL_COLOR, "REAL vehicle"),
            ("raycast", PHANTOM_COLOR, "ray-cast phantom"),
            ("legacy_additive", LEGACY_COLOR, "legacy_additive"))):
        counts = dict(zip(rows[method]["ring_ids"], rows[method]["points_per_ring"]))
        ax.bar(base + (k - 1) * width, [counts.get(i, 0) for i in ids], width=width,
               color=colour, label=f"{label} ({rows[method]['points']} pts)")
    ax.set_xticks(base)
    ax.set_xticklabels([f"{i}\n{10 - 2 * i:+d}" for i in ids], fontsize=9)
    ax.set_title("Points per laser channel")
    ax.set_xlabel("channel / elevation [deg]")
    ax.set_ylabel("points")
    ax.legend(framealpha=0.92)

    scores = " | ".join(
        f"{label}: {rows[m]['best_score'] if rows[m]['best_score'] is not None else 'no box'}"
        for m, label in (("real", "real"), ("removed", "removed (control)"),
                         ("raycast", "ray cast"), ("legacy_additive", "legacy_additive")))
    fig.suptitle(
        "Ray-cast phantom placed exactly where the real CARLA vehicle was -- "
        f"step {primary_step}, same pose, same mesh\n"
        f"PointPillars car score (threshold {threshold}):  {scores}",
        fontsize=13, fontweight="bold", y=1.045)
    fig.savefig(path)
    plt.close(fig)
    return path


def write_table(frames: list[dict], path: Path, *, threshold: float, run: str) -> Path:
    lines = [
        "# Real recorded vehicle vs. ray-cast phantom at the same pose, through PointPillars", "",
        f"Run: `{run}`  ",
        f"Detector: avstack `MMDetObjectDetector3D`, pointpillars / carla-vehicle, "
        f"decision threshold {threshold}.  ",
        "The real vehicle's own returns are deleted and the mesh is ray cast at the pose they "
        "were fitted to; `removed` is the control with nothing put back; `legacy_additive` gets "
        "the real vehicle's own point budget.  ",
        "**Scores are comparable to each other only.** The checkpoint was trained on a 32-channel "
        "+2.4..-17.6 deg rig at 1.6 m; this rig is 16-channel, +10..-20 deg at 2.03 m.", "",
        "## Pose refit", "",
        "| step | yaw [deg] | translation in base_link [m] | shift vs. stored pose | "
        "crop pts | fit residual mean / p90 |",
        "|---:|---:|---|---|---:|---|",
    ]
    for f in frames:
        p = f["pose"]
        lines.append(
            f"| {f['step']} | {p['yaw_deg']:+.2f} | "
            f"({p['translation_m'][0]:+.3f}, {p['translation_m'][1]:+.3f}, "
            f"{p['translation_m'][2]:+.3f}) | "
            f"dx {p['shift_m'][0]:+.2f}, dy {p['shift_m'][1]:+.2f}, "
            f"dyaw {p['shift_yaw_deg']:+.2f} deg | {p['crop_points']} | "
            f"{p['residual_mean_mm']:.0f} / {p['residual_p90_mm']:.0f} mm |")
    lines += ["", "## Detection and geometry", "",
              "| step | condition | points | rings | per-ring | height [m] | range [m] | "
              "azimuth span [deg] | off-beam | detected | score | centre err [m] |",
              "|---:|---|---:|---:|---|---:|---|---:|---:|:-:|---:|---:|"]

    def cell(value, fmt="{:.2f}", dash="-"):
        return dash if value is None else fmt.format(value)

    for f in frames:
        for method in ("real", "removed", "raycast", "legacy_additive"):
            r = f["methods"][method]
            rng = ("-" if r["range_min_m"] is None
                   else f"{r['range_min_m']:.2f}-{r['range_max_m']:.2f}")
            lines.append(
                f"| {f['step']} | `{method}` | {r['points']} | {r['rings_hit']} | "
                f"{r['points_per_ring'] or '-'} | {cell(r['height_m'])} | {rng} | "
                f"{cell(r['azimuth_span_deg'], '{:.1f}')} | "
                f"{cell(r['off_beam_fraction'], '{:.3f}')} | "
                f"{'yes' if r['detected'] else 'NO'} | "
                f"{r['best_score'] if r['best_score'] is not None else 'no box'} | "
                f"{cell(r['centre_error_m'])} |")
    lines += [
        "",
        "`off-beam` is the fraction of points that do not sit on a nominal beam elevation. It "
        "reads 1.000 for `real` and `legacy_additive` for different reasons. The ray cast fires "
        "the grid, so its returns are on beams by construction (0.000). The **recorded** points "
        "are on beams too, but this frame measures elevation from `base_link` xyz rather than "
        "from the cloud's own `elevation` field, and the rig's 0.86 deg pitch costs about "
        "0.16 deg -- more than the 0.01 deg tolerance. Their 1.000 is that reconstruction, not a "
        "property of the sensor; "
        "`avsec_user_attacks.real_vs_phantom` measures the same points from the recorded polar "
        "fields and gets 0.000. `legacy_additive`'s 1.000 is real: surface sampling puts points "
        "at arbitrary elevations.",
        "",
        "`legacy_additive` returns a cloud 1.60 m tall at every pose -- the mesh's full height, "
        "far side and underside included -- while the real vehicle and the ray cast return "
        "0.89-1.40 m, which is what a sensor that only sees the near surface can report.",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --- entry point ----------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[66, 70, 74, 99])
    parser.add_argument("--primary-step", type=int, default=99,
                        help="frame drawn in the figure; 99 is where the stored pose is exact")
    parser.add_argument("--cluster", type=Path, default=DEFAULT_CLUSTER)
    parser.add_argument("--mesh", type=Path, default=DEFAULT_CAR_PLY)
    parser.add_argument("--model", default="pointpillars")
    parser.add_argument("--dataset", default="carla-vehicle")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--detector-threshold", type=float, default=0.05)
    parser.add_argument("--near-radius", type=float, default=3.0)
    parser.add_argument("--azimuth-width", type=float, default=180.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    from avsectester.runlog import RunLog

    args = build_arg_parser().parse_args(argv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    log = RunLog.read(Path(args.run))
    cluster = np.load(args.cluster)["obj_xyz"].astype(np.float64)

    steps = sorted(set(args.steps) | {args.primary_step})
    recovered = {s: recover_frame(log, s) for s in steps}
    print("== pose refit ==", flush=True)
    poses = {}
    for s in steps:
        poses[s] = refit_pose(recovered[s], cluster,
                              yaw_deg=RECOVERED_POSE["base_link_yaw_deg"],
                              translation_m=RECOVERED_POSE["base_link_t_m"])
        p = poses[s]
        print(f"  step {s}: yaw {p['yaw_deg']:+.2f} deg, t "
              f"{[round(v, 3) for v in p['translation_m']]}, shift "
              f"{[round(v, 2) for v in p['shift_m']]} / {p['shift_yaw_deg']:+.2f} deg, "
              f"{p['crop_points']} crop pts, residual {p['residual_mean_mm']:.0f} mm"
              f"{'  [AT SEARCH BOUNDARY]' if p['at_search_boundary'] else ''}",
              flush=True)

    detector = Detector(model=args.model, dataset=args.dataset, gpu=args.gpu,
                        threshold=min(args.detector_threshold, args.threshold))
    try:
        print("\n== detection ==", flush=True)
        frames = [run_frame(detector, recovered[s], poses[s], mesh_path=args.mesh,
                            cluster_obj=cluster, azimuth_width_deg=args.azimuth_width,
                            seed=args.seed, threshold=args.threshold,
                            near_radius_m=args.near_radius) for s in steps]
    finally:
        detector.close()

    fig_path = figure(frames, recovered, outdir / "fig7_real_vs_fake_detection.png",
                      primary_step=args.primary_step, threshold=args.threshold)
    table_path = write_table(frames, outdir / "real_vs_fake_detection_table.md",
                             threshold=args.threshold, run=str(args.run))
    payload = {"run": str(args.run), "threshold": args.threshold,
               "primary_step": args.primary_step,
               "frames": [{k: v for k, v in f.items() if k != "_built"} for f in frames]}
    (outdir / "real_vs_fake_detection.json").write_text(json.dumps(payload, indent=2),
                                                        encoding="utf-8")
    print(f"\nwrote {fig_path}\nwrote {table_path}\n"
          f"wrote {outdir / 'real_vs_fake_detection.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
