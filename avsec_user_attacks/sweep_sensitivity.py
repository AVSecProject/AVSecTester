"""Why does the ray-cast phantom score *lower* at 10 m than at 15 m?

The headline sweep (``detector_sweep``) found a non-monotonic curve: 243 injected points at 10 m
scored 0.233 while 102 points at 15 m scored 0.377. More points, lower score. Either the score
genuinely falls with proximity -- which would be a finding about the attack -- or the score
surface is simply rough at this scale and 10 m happened to land in a dip, which would be a
finding about the *detector* and would mean the single-distance numbers must not be over-read.

Two scans separate those:

**distance**
    a fine scan in 0.5 m steps through both points, so a dip one sample wide is visible as a dip
    rather than as a trend.
**yaw**
    the phantom rotated a few degrees either way at the same distance. The body does not change,
    so anything the score does here is the detector reacting to which beams land where.

Each row also carries the geometry that could explain a dip -- how many laser rings reached the
body, how tall the returned cloud is, how wide it spans -- so a drop can be attributed rather
than guessed at.

Run (inside the carla-experiment image, with the carla-vehicle checkpoint linked)::

    python -m avsec_user_attacks.sweep_sensitivity \\
        --run results/_smoke_inject_dense/runs/segment-00000/seed-0/clean \\
        --step 70 --outdir results/presentation
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .detector_sweep import CAR_TYPES, Detector, RecoveredFrame, recover_frame
from .meshes import DEFAULT_CAR_PLY
from .offline_comparison import run_legacy_additive, run_raycast

RAY_COLOR = "#ff2d55"
LEGACY_COLOR = "#9aa0a6"


def probe(detector: Detector, frame: RecoveredFrame, *, mesh: Path, distance_m: float,
          yaw_deg: float, lateral_m: float, method: str, threshold: float,
          near_radius_m: float, num_points: int, seed: int,
          azimuth_width_deg: float) -> dict:
    """One injection at one (distance, yaw), through the detector, with its geometry."""
    if method == "raycast":
        result = run_raycast(frame.background, frame.beam, mesh, distance_m=distance_m,
                             lateral_m=lateral_m, yaw_deg=yaw_deg,
                             sensor_height_m=frame.sensor_height_m, azimuth_center_deg=0.0,
                             azimuth_width_deg=azimuth_width_deg)
        keep_background = result.keep_background
    else:
        result = run_legacy_additive(frame.background, frame.beam, mesh, distance_m=distance_m,
                                     lateral_m=lateral_m, yaw_deg=yaw_deg,
                                     sensor_height_m=frame.sensor_height_m,
                                     num_points=num_points, seed=seed)
        keep_background = result.keep_background

    injected = result.injected_xyz
    xyz = np.concatenate([frame.background.xyz[keep_background], injected], axis=0)
    detections = detector(xyz, np.zeros(len(xyz)))
    target = np.array([distance_m, lateral_m])
    near = sorted((d for d in detections
                   if d["type"] in CAR_TYPES
                   and np.linalg.norm(np.asarray(d["xyz"][:2]) - target) <= near_radius_m),
                  key=lambda d: -d["score"])
    best = near[0] if near else None

    if len(injected):
        _, azimuth, elevation = frame.beam.spherical_of(injected)
        rings = np.unique(frame.beam.nearest_channel_of(elevation))
        geometry = {
            "rings_hit": int(len(rings)),
            "ring_ids": rings.tolist(),
            "height_m": float(np.ptp(injected[:, 2])),
            "top_z_m": float(injected[:, 2].max()),
            "azimuth_span_deg": float(np.degrees(np.ptp(np.unwrap(np.sort(azimuth))))),
            "depth_m": float(np.ptp(injected[:, 0])),
        }
    else:
        geometry = {"rings_hit": 0, "ring_ids": [], "height_m": None, "top_z_m": None,
                    "azimuth_span_deg": None, "depth_m": None}

    return {
        "method": method, "distance_m": round(distance_m, 2), "yaw_deg": round(yaw_deg, 2),
        "injected_points": int(len(injected)),
        "background_removed": int((~keep_background).sum()),
        "detected": bool(best is not None and best["score"] >= threshold),
        "best_score": round(best["score"], 4) if best else None,
        "centre_error_m": (round(float(np.linalg.norm(
            np.asarray(best["xyz"][:2]) - target)), 2) if best else None),
        **geometry,
    }


def figure(distance_rows: list[dict], yaw_rows: list[dict], path: Path, *, threshold: float,
           step: int, yaw_distances: list[float]) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 11,
                         "axes.titlesize": 12.5, "axes.titleweight": "bold",
                         "axes.grid": True, "grid.alpha": 0.25,
                         "figure.facecolor": "white", "savefig.bbox": "tight"})
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.2),
                             gridspec_kw={"width_ratios": [1.15, 1.0, 1.0]})
    # The middle panel carries a y-axis on both sides; without the extra gap its labels land on
    # top of the neighbouring panels.
    fig.subplots_adjust(wspace=0.42)

    # --- score vs distance, finely sampled -------------------------------------------------
    ax = axes[0]
    rows = sorted((r for r in distance_rows if r["method"] == "raycast"),
                  key=lambda r: r["distance_m"])
    xs = [r["distance_m"] for r in rows]
    ys = [r["best_score"] if r["best_score"] is not None else 0.0 for r in rows]
    ax.plot(xs, ys, marker="o", ms=5, color=RAY_COLOR, lw=2.0, label="ray cast + shadow")
    for marker_x in (10.0, 15.0):
        hit = next((r for r in rows if abs(r["distance_m"] - marker_x) < 1e-6), None)
        if hit is not None:
            ax.annotate(f"{marker_x:.0f} m\n{hit['best_score']}",
                        (marker_x, hit["best_score"] or 0.0), textcoords="offset points",
                        xytext=(0, 16), ha="center", fontsize=9, fontweight="bold",
                        color="#1d3557",
                        arrowprops=dict(arrowstyle="->", color="#1d3557", lw=1.1))
    ax.axhline(threshold, color="#1d3557", ls="--", lw=1.5, label=f"threshold {threshold}")
    ax.set_xlabel("phantom distance straight ahead [m]")
    ax.set_ylabel("best car score")
    ax.set_title("Score vs. distance, 0.5 m steps")
    top = max(ys) if ys else 1.0
    ax.set_ylim(min(ys + [threshold]) - 0.06, top + 0.14)
    ax.legend(loc="upper right", framealpha=0.9)

    # --- what the geometry does over the same range -----------------------------------------
    ax = axes[1]
    ax.plot(xs, [r["injected_points"] for r in rows], marker="o", ms=4, color="#0b7285",
            lw=1.8, label="injected points")
    ax.set_xlabel("phantom distance [m]")
    ax.set_ylabel("injected points", color="#0b7285")
    ax.tick_params(axis="y", labelcolor="#0b7285")
    ax.set_yscale("log")
    twin = ax.twinx()
    twin.plot(xs, [r["rings_hit"] for r in rows], marker="s", ms=4, color="#f08c00", lw=1.8,
              label="laser rings on the body")
    twin.set_ylabel("rings hit", color="#f08c00")
    twin.tick_params(axis="y", labelcolor="#f08c00")
    twin.grid(False)
    ax.set_title("Points and rings fall smoothly")
    handles = ax.get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
    ax.legend(handles, ["injected points", "laser rings on the body"], loc="upper right",
              framealpha=0.9)

    # --- score vs yaw --------------------------------------------------------------------
    ax = axes[2]
    palette = ["#ff2d55", "#0b7285", "#f08c00", "#7048e8"]
    for colour, target in zip(palette, yaw_distances):
        series = sorted((r for r in yaw_rows
                         if r["method"] == "raycast" and abs(r["distance_m"] - target) < 1e-6),
                        key=lambda r: r["yaw_deg"])
        if not series:
            continue
        ax.plot([r["yaw_deg"] for r in series],
                [r["best_score"] if r["best_score"] is not None else 0.0 for r in series],
                marker="o", ms=5, lw=2.0, color=colour, label=f"{target:.0f} m")
    ax.axhline(threshold, color="#1d3557", ls="--", lw=1.5, label=f"threshold {threshold}")
    ax.set_xlabel("phantom yaw [deg]  (180 = facing the ego)")
    ax.set_ylabel("best car score")
    ax.set_title("Score vs. yaw, same body")
    ax.legend(loc="best", framealpha=0.9)

    fig.suptitle("Is the 10 m dip a trend or a rough score surface?  "
                 f"PointPillars (carla-vehicle), frame step {step}",
                 fontsize=13.5, fontweight="bold", y=1.04)
    fig.savefig(path)
    plt.close(fig)
    return path


def write_table(distance_rows: list[dict], yaw_rows: list[dict], path: Path, *,
                threshold: float, step: int) -> Path:
    def block(title: str, rows: list[dict], key: str, unit: str) -> list[str]:
        out = [f"## {title}", "",
               f"| {key} | method | injected pts | rings | ring ids | cloud height [m] | "
               "top z [m] | azimuth span [deg] | detected | score |",
               "|---:|---|---:|---:|---|---:|---:|---:|:-:|---:|"]
        for r in rows:
            def cell(value, fmt="{:.2f}"):
                return "-" if value is None else fmt.format(value)
            out.append(
                f"| {r[key]}{unit} | `{r['method']}` | {r['injected_points']} | "
                f"{r['rings_hit']} | {r['ring_ids'] or '-'} | {cell(r['height_m'])} | "
                f"{cell(r['top_z_m'])} | {cell(r['azimuth_span_deg'], '{:.1f}')} | "
                f"{'yes' if r['detected'] else 'NO'} | "
                f"{r['best_score'] if r['best_score'] is not None else 'no box'} |")
        out.append("")
        return out

    lines = [f"# Sensitivity of the phantom's score to distance and yaw (frame step {step})", "",
             f"Decision threshold {threshold}. Detector score cut 0.05, so a sub-threshold best "
             "score is reported rather than no box at all.",
             "**Scores are comparable to each other only** -- the checkpoint was trained on a "
             "32-channel +2.4..-17.6 deg rig at 1.6 m, this rig is 16-channel +10..-20 deg at "
             "2.03 m.", ""]
    lines += block("Distance scan (yaw 180 deg)", distance_rows, "distance_m", " m")
    lines += block("Yaw scan", yaw_rows, "yaw_deg", " deg")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--step", type=int, default=70)
    parser.add_argument("--distance-start", type=float, default=8.0)
    parser.add_argument("--distance-stop", type=float, default=16.0)
    parser.add_argument("--distance-step", type=float, default=0.5)
    parser.add_argument("--yaw-distances", type=float, nargs="+", default=[10.0, 15.0])
    parser.add_argument("--yaws", type=float, nargs="+",
                        default=[170.0, 175.0, 180.0, 185.0, 190.0])
    parser.add_argument("--methods", nargs="+", default=["raycast"],
                        choices=["raycast", "legacy_additive"])
    parser.add_argument("--mesh", type=Path, default=DEFAULT_CAR_PLY)
    parser.add_argument("--model", default="pointpillars")
    parser.add_argument("--dataset", default="carla-vehicle")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--detector-threshold", type=float, default=0.05)
    parser.add_argument("--lateral", type=float, default=0.0)
    parser.add_argument("--num-points", type=int, default=400)
    parser.add_argument("--azimuth-width", type=float, default=90.0)
    parser.add_argument("--near-radius", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    from avsectester.runlog import RunLog

    args = build_arg_parser().parse_args(argv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    frame = recover_frame(RunLog.read(Path(args.run)), args.step)
    print(f"frame step {frame.step}: {len(frame.background.xyz)} points, LiDAR "
          f"{frame.sensor_height_m:.2f} m above the road", flush=True)

    distances = np.arange(args.distance_start, args.distance_stop + 1e-9, args.distance_step)
    detector = Detector(model=args.model, dataset=args.dataset, gpu=args.gpu,
                        threshold=min(args.detector_threshold, args.threshold))
    common = dict(mesh=args.mesh, lateral_m=args.lateral, threshold=args.threshold,
                  near_radius_m=args.near_radius, num_points=args.num_points, seed=args.seed,
                  azimuth_width_deg=args.azimuth_width)
    try:
        print("\n== distance scan ==", flush=True)
        distance_rows = []
        for method in args.methods:
            for d in distances:
                row = probe(detector, frame, distance_m=float(d), yaw_deg=180.0, method=method,
                            **common)
                distance_rows.append(row)
                print(f"  {row['distance_m']:5.1f} m {method:16s} pts={row['injected_points']:4d} "
                      f"rings={row['rings_hit']:2d} score={row['best_score']}", flush=True)

        print("\n== yaw scan ==", flush=True)
        yaw_rows = []
        for method in args.methods:
            for d in args.yaw_distances:
                for yaw in args.yaws:
                    row = probe(detector, frame, distance_m=float(d), yaw_deg=float(yaw),
                                method=method, **common)
                    yaw_rows.append(row)
                    print(f"  {d:5.1f} m yaw {yaw:6.1f} {method:16s} "
                          f"pts={row['injected_points']:4d} rings={row['rings_hit']:2d} "
                          f"score={row['best_score']}", flush=True)
    finally:
        detector.close()

    fig_path = figure(distance_rows, yaw_rows, outdir / "fig8_score_sensitivity.png",
                      threshold=args.threshold, step=frame.step,
                      yaw_distances=list(args.yaw_distances))
    table_path = write_table(distance_rows, yaw_rows, outdir / "score_sensitivity_table.md",
                             threshold=args.threshold, step=frame.step)
    (outdir / "score_sensitivity.json").write_text(
        json.dumps({"run": str(args.run), "step": frame.step, "threshold": args.threshold,
                    "distance_scan": distance_rows, "yaw_scan": yaw_rows}, indent=2),
        encoding="utf-8")
    print(f"\nwrote {fig_path}\nwrote {table_path}\n"
          f"wrote {outdir / 'score_sensitivity.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
