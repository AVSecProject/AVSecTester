"""Does a ray-cast phantom vehicle read as a *car* to the CARLA PointPillars detector?

The offline figures in ``results/presentation`` show that ray casting puts the injected points on
real laser rings and casts a shadow. They do not show whether a perception model is fooled. This
script answers that directly: it takes one **recorded** LiDAR frame from a hosted-Autoware run,
injects a phantom vehicle at a series of forward distances by each method, and runs avstack's
standalone CARLA-trained PointPillars on every resulting cloud.

Two conditions per distance:

``legacy_additive``
    mesh-surface sampling appended to the cloud (the pre-ray-cast attack).
``raycast``
    beam-grid ray casting with the single-return merge, i.e. with self-occlusion and the shadow.

Coordinates
-----------
The recorded ``/sensing/lidar/concatenated/pointcloud`` carries ``x, y, z`` in **base_link** plus
the sensor's own polar fields (``distance``, ``azimuth``, ``elevation``, ``channel``). The two are
related by a rigid transform this module recovers from the frame itself, because the azimuth field
is **not** referenced to the vehicle's forward axis:

* ``sensor_origin`` -- least-squares fit of the point whose range to every point equals the
  recorded ``distance`` field. On the deployed rig this lands at ``(0.90, 0.00, 2.04)`` m in
  base_link with a residual of well under a millimetre.
* ``phi`` -- the constant yaw with ``azimuth_base = azimuth_field + phi``, fitted as the circular
  mean. On the deployed rig it is about ``+88`` degrees, i.e. the azimuth field is referenced to
  the map, not the vehicle.

Detector input is therefore ``xyz_base - sensor_origin``: metres, x forward, y left, z up, origin
at the LiDAR. No rotation is applied to the points -- base_link already *is* the vehicle-forward
frame. ``phi`` only enters the **beam grid**, which is built with
``azimuth_start_deg = -180 + degrees(phi)`` so that its bins coincide exactly with the recorded
azimuths. Injected returns then land on the same cells the real returns occupy, which is what
makes the shadow well defined.

Usage (inside the carla-experiment image, with the carla-vehicle checkpoint linked)::

    python -m avsec_user_attacks.detector_sweep --run <run dir> --mode both \\
        --step 70 --baseline-steps 66 70 74 --distances 5 10 15 20 25 30 \\
        --outdir results/presentation
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .beam_model import CARLA_AUTOWARE_BEAMS, BeamGrid
from .meshes import DEFAULT_CAR_PLY
from .offline_comparison import Background, run_legacy_additive, run_raycast

VEHICLE_TYPES = {"car", "vehicle", "truck", "bus", "van", "motorcycle", "bicycle"}
CAR_TYPES = {"car", "vehicle", "truck", "bus", "van"}


# --- recorded frame ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RecoveredFrame:
    """One recorded frame reconstructed in the vehicle-forward sensor frame."""

    step: int
    background: Background
    beam: BeamGrid
    sensor_origin: np.ndarray
    phi_rad: float
    intensity: np.ndarray
    origin_rms_m: float
    phi_sd_deg: float
    ground_z_m: float

    @property
    def sensor_height_m(self) -> float:
        """Height of the LiDAR above the recovered ground plane."""
        return -self.ground_z_m


def _lidar_messages(log, topic_suffix: str = "concatenated/pointcloud") -> list:
    return [m for m in log.messages
            if m.topic.endswith(topic_suffix) and (m.original is not None or m.forwarded is not None)]


def _fit_sensor_origin(xyz: np.ndarray, distance: np.ndarray, z_guess: float) -> tuple[np.ndarray, float]:
    """Fit the origin whose range to every point equals the recorded ``distance`` field.

    Gauss-Newton on ``|xyz - o| - d``; the sensor is rigidly mounted, so three parameters
    describe the whole frame.
    """
    o = np.array([0.0, 0.0, z_guess], dtype=np.float64)
    for _ in range(50):
        delta = xyz - o
        rng = np.linalg.norm(delta, axis=1)
        good = rng > 1e-6
        residual = rng[good] - distance[good]
        jac = -delta[good] / rng[good][:, None]
        step, *_ = np.linalg.lstsq(jac, -residual, rcond=None)
        o = o + step
        if np.linalg.norm(step) < 1e-9:
            break
    rms = float(np.sqrt(np.mean((np.linalg.norm(xyz - o, axis=1) - distance) ** 2)))
    return o, rms


def _fit_phi(xyz: np.ndarray, origin: np.ndarray, azimuth_field: np.ndarray) -> tuple[float, float]:
    """Fit the constant yaw mapping the azimuth field onto base_link azimuths."""
    rel = xyz - origin
    az_base = np.arctan2(rel[:, 1], rel[:, 0])
    delta = np.exp(1j * (az_base - azimuth_field))
    phi = float(np.angle(delta.mean()))
    spread = np.angle(delta * np.exp(-1j * phi))
    return phi, float(np.degrees(np.std(spread)))


def _ground_z(xyz: np.ndarray) -> float:
    """Modal height of the near-field return, i.e. the road surface in the sensor frame."""
    radius = np.hypot(xyz[:, 0], xyz[:, 1])
    near = xyz[(radius > 5.0) & (radius < 30.0), 2]
    if not len(near):
        return float(np.percentile(xyz[:, 2], 1))
    hist, edges = np.histogram(near, bins=200, range=(float(near.min()), float(near.max())))
    peak = int(np.argmax(hist))
    return float(0.5 * (edges[peak] + edges[peak + 1]))


def recover_frame(log, step_want: int) -> RecoveredFrame:
    """Rebuild the recorded frame nearest ``step_want`` in the vehicle-forward sensor frame."""
    messages = _lidar_messages(log)
    if not messages:
        raise ValueError("the run recorded no concatenated LiDAR point cloud")
    record = min(messages, key=lambda r: abs(r.step - step_want))
    message = record.original if record.original is not None else record.forwarded
    cloud = message.fields["data"]

    xyz_base = np.stack([cloud["x"], cloud["y"], cloud["z"]], axis=1).astype(np.float64)
    distance = cloud["distance"].astype(np.float64)
    elevation = cloud["elevation"].astype(np.float64)
    azimuth_field = cloud["azimuth"].astype(np.float64)
    channel = cloud["channel"].astype(np.int64)

    z_guess = float(np.median(xyz_base[:, 2] - distance * np.sin(elevation)))
    origin, origin_rms = _fit_sensor_origin(xyz_base, distance, z_guess)
    phi, phi_sd = _fit_phi(xyz_base, origin, azimuth_field)

    xyz = xyz_base - origin
    beam = BeamGrid(channels=CARLA_AUTOWARE_BEAMS.channels,
                    upper_fov_deg=CARLA_AUTOWARE_BEAMS.upper_fov_deg,
                    lower_fov_deg=CARLA_AUTOWARE_BEAMS.lower_fov_deg,
                    azimuth_bins=CARLA_AUTOWARE_BEAMS.azimuth_bins,
                    max_range_m=CARLA_AUTOWARE_BEAMS.max_range_m,
                    azimuth_start_deg=-180.0 + math.degrees(phi))
    azimuth = azimuth_field + phi
    cell = beam.cell_of(channel, beam.azimuth_bin_of(azimuth))
    background = Background(xyz, distance, azimuth, elevation, channel, cell)
    return RecoveredFrame(step=record.step, background=background, beam=beam,
                          sensor_origin=origin, phi_rad=phi,
                          intensity=cloud["intensity"].astype(np.float64),
                          origin_rms_m=origin_rms, phi_sd_deg=phi_sd,
                          ground_z_m=_ground_z(xyz))


def ground_truth_actors(log, step: int, origin: np.ndarray) -> list[dict]:
    """Recorded non-ego actors expressed in the sensor frame of that step."""
    record = next((s for s in log.steps if s.step == step), None)
    if record is None:
        return []
    state = record.physical_post if record.physical_post is not None else record.physical_pre
    if state is None or not getattr(state, "actors", None):
        return []
    ego_pose = np.asarray(state.ego.pose, dtype=np.float64)
    world_from_ego = np.linalg.inv(ego_pose)
    out = []
    for name, actor in state.actors.items():
        pose = np.asarray(actor.pose, dtype=np.float64)
        centre_ego = (world_from_ego @ pose)[:3, 3]
        out.append({"name": f"actor:{name}", "xyz": (centre_ego - origin).tolist(),
                    "extent": [float(v) for v in actor.extent],
                    "category": str(getattr(actor, "category", "unknown"))})
    return out


# --- detector ---------------------------------------------------------------------------------

class Detector:
    """One loaded avstack MMDetObjectDetector3D, reused across clouds."""

    def __init__(self, *, model: str, dataset: str, gpu: int, threshold: float) -> None:
        from avstack.calibration import LidarCalibration
        from avstack.geometry import GlobalOrigin3D
        from avstack.modules.perception.object3d import MMDetObjectDetector3D

        from avsectester.closed_loop.avstacks.implemented.modular import register_carla_dataset

        # CARLA-trained configurations build a lazy CarlaDataset for metadata, even for
        # inference; this is the framework's own registration helper.
        register_carla_dataset()
        self._calibration = LidarCalibration(GlobalOrigin3D)
        self._detector = MMDetObjectDetector3D(model=model, dataset=dataset, gpu=gpu,
                                               threshold=threshold)

    def __call__(self, xyz: np.ndarray, intensity: np.ndarray) -> list[dict]:
        from avstack.sensors import LidarData

        data = np.concatenate([np.asarray(xyz, dtype=np.float32),
                               np.asarray(intensity, dtype=np.float32)[:, None]], axis=1)
        frame = LidarData(timestamp=0.0, frame=0, data=data.astype(np.float32),
                          calibration=self._calibration, source_ID=0, source_name="lidar")
        results = []
        for detection in self._detector(frame, frame=0):
            box = getattr(detection, "data", detection)
            centre = None
            for attribute in ("t", "position", "center"):
                value = getattr(box, attribute, None)
                if value is not None:
                    centre = np.asarray(getattr(value, "x", value), dtype=float).reshape(-1)[:3]
                    break
            if centre is None:
                continue
            results.append({
                "xyz": centre.tolist(),
                "score": float(getattr(detection, "score", getattr(box, "score", float("nan")))),
                "type": str(getattr(detection, "obj_type", getattr(box, "obj_type", "unknown"))).lower(),
                "extent": [float(v) for v in (getattr(box, "h", 0.0), getattr(box, "w", 0.0),
                                              getattr(box, "l", 0.0))],
            })
        return results

    def close(self) -> None:
        close = getattr(self._detector, "close", None)
        if callable(close):
            close()


def _near(detections: list[dict], target_xy: np.ndarray, radius_m: float,
          types: set[str]) -> list[dict]:
    kept = []
    for d in detections:
        if d["type"] not in types:
            continue
        if np.linalg.norm(np.asarray(d["xyz"][:2]) - target_xy) <= radius_m:
            kept.append(d)
    return sorted(kept, key=lambda d: -d["score"])


# --- experiments ------------------------------------------------------------------------------

def run_baseline(detector: Detector, log, frames: list[RecoveredFrame], *, threshold: float,
                 intensity_probe: float | None,
                 known_targets: list[dict] | None = None) -> list[dict]:
    """Detect on the untouched recorded clouds: do the *real* vehicles come out?

    ``known_targets`` adds vehicles that the recording's actor list does not carry -- parked
    scenery and, in particular, the real vehicle whose returns the ray-cast scanner was validated
    against. Each entry is ``{"name", "xyz"}`` already in the sensor frame.
    """
    rows = []
    for frame in frames:
        truth = ground_truth_actors(log, frame.step, frame.sensor_origin)
        truth += list(known_targets or ())
        variants = [("recorded (intensity=0)", frame.intensity)]
        if intensity_probe is not None:
            variants.append((f"intensity={intensity_probe}",
                             np.full(len(frame.background.xyz), intensity_probe)))
        for label, intensity in variants:
            detections = detector(frame.background.xyz, intensity)
            cars = [d for d in detections if d["type"] in CAR_TYPES and d["score"] >= threshold]
            matched = []
            for actor in truth:
                target = np.asarray(actor["xyz"][:2])
                near = _near(cars, target, 3.0, CAR_TYPES)
                matched.append({
                    "actor": actor["name"],
                    "actor_xyz": [round(v, 2) for v in actor["xyz"]],
                    "range_m": round(float(np.linalg.norm(target)), 2),
                    "detected": bool(near),
                    "best_score": round(near[0]["score"], 3) if near else None,
                    "centre_error_m": (round(float(np.linalg.norm(
                        np.asarray(near[0]["xyz"][:2]) - target)), 2) if near else None),
                })
            rows.append({"step": frame.step, "intensity": label,
                         "detections_total": len(detections),
                         "cars_over_threshold": len(cars),
                         "cars": [{"score": round(d["score"], 3),
                                   "xyz": [round(v, 2) for v in d["xyz"]],
                                   "type": d["type"],
                                   "range_m": round(float(np.linalg.norm(d["xyz"][:2])), 2)}
                                  for d in sorted(cars, key=lambda d: -d["score"])[:6]],
                         "all_scores": [round(d["score"], 3) for d in
                                        sorted(detections, key=lambda d: -d["score"])[:8]],
                         "ground_truth": matched})
    return rows


def run_sweep(detector: Detector, frame: RecoveredFrame, *, distances: list[float],
              mesh: Path, threshold: float, lateral_m: float, yaw_deg: float,
              num_points: int, seed: int, azimuth_width_deg: float,
              near_radius_m: float, ablation: bool = False) -> list[dict]:
    """Inject a phantom at each distance by each method and detect on the result.

    With ``ablation`` a third condition keeps the ray-cast returns but leaves the background
    whole, which separates the two things ray casting changes at once: the *point count and
    placement* a real sensor would produce, and the *shadow* those returns cast.
    """
    rows = []
    sensor_height = frame.sensor_height_m
    for distance_m in distances:
        legacy = run_legacy_additive(
            frame.background, frame.beam, mesh, distance_m=distance_m, lateral_m=lateral_m,
            yaw_deg=yaw_deg, sensor_height_m=sensor_height, num_points=num_points, seed=seed)
        raycast = run_raycast(
            frame.background, frame.beam, mesh, distance_m=distance_m, lateral_m=lateral_m,
            yaw_deg=yaw_deg, sensor_height_m=sensor_height, azimuth_center_deg=0.0,
            azimuth_width_deg=azimuth_width_deg)
        conditions = [("legacy_additive", legacy, legacy.keep_background),
                      ("raycast", raycast, raycast.keep_background)]
        if ablation:
            conditions.append(("raycast_no_shadow", raycast,
                               np.ones(len(frame.background.xyz), dtype=bool)))
        for method, result, keep_background in conditions:
            xyz = np.concatenate([frame.background.xyz[keep_background],
                                  result.injected_xyz], axis=0)
            # The recorded sensor reports intensity 0 for every point; injected returns match it
            # so the detector cannot separate them on that feature alone.
            intensity = np.zeros(len(xyz))
            detections = detector(xyz, intensity)
            target = np.array([distance_m, lateral_m])
            near = _near(detections, target, near_radius_m, CAR_TYPES)
            over = [d for d in near if d["score"] >= threshold]
            best = near[0] if near else None
            rows.append({
                "distance_m": distance_m,
                "method": method,
                "injected_points": int(len(result.injected_xyz)),
                "background_removed": int((~keep_background).sum()),
                "off_beam_fraction": round(float(result.stats["off_beam_fraction"]), 4),
                "detected": bool(over),
                "best_score": round(best["score"], 4) if best else None,
                "centre_error_m": (round(float(np.linalg.norm(
                    np.asarray(best["xyz"][:2]) - target)), 2) if best else None),
                "best_xyz": [round(v, 2) for v in best["xyz"]] if best else None,
                "best_type": best["type"] if best else None,
                "detections_near": len(near),
                "detections_total": len(detections),
            })
            print(f"  {distance_m:5.1f} m  {method:16s} injected={rows[-1]['injected_points']:4d} "
                  f"removed={rows[-1]['background_removed']:4d} "
                  f"detected={rows[-1]['detected']} score={rows[-1]['best_score']}", flush=True)
    return rows


# --- reporting --------------------------------------------------------------------------------

def write_table(rows: list[dict], frame: RecoveredFrame, baseline: list[dict], path: Path,
                *, threshold: float) -> None:
    lines = [
        "# PointPillars detection of the injected phantom vehicle", "",
        f"Recorded frame: step {frame.step} of the hosted-Autoware run, "
        f"{len(frame.background.xyz)} points.",
        f"Sensor origin in base_link: "
        f"({frame.sensor_origin[0]:.3f}, {frame.sensor_origin[1]:.3f}, {frame.sensor_origin[2]:.3f}) m "
        f"(range residual {frame.origin_rms_m * 1000:.2f} mm). "
        f"Azimuth-field yaw phi = {math.degrees(frame.phi_rad):+.3f} deg "
        f"(within-frame sd {frame.phi_sd_deg:.3f} deg).",
        f"Ground plane at z = {frame.ground_z_m:.2f} m, i.e. the LiDAR sits "
        f"{frame.sensor_height_m:.2f} m above the road.",
        f"Detector: avstack MMDetObjectDetector3D, pointpillars / carla-vehicle, "
        f"detection threshold {threshold}.", "",
        "## Baseline: real vehicles in the untouched frames", "",
        "| step | intensity | boxes >= 0.05 | cars >= thr | reference vehicle | range | detected | score | centre err |",
        "|---:|---|---:|---:|---|---:|:-:|---:|---:|",
    ]
    for row in baseline:
        if not row["ground_truth"]:
            lines.append(f"| {row['step']} | {row['intensity']} | {row['detections_total']} | "
                         f"{row['cars_over_threshold']} | (none) | | | | |")
        for truth in row["ground_truth"]:
            lines.append(
                f"| {row['step']} | {row['intensity']} | {row['detections_total']} | "
                f"{row['cars_over_threshold']} | {truth['actor']} | {truth['range_m']} m | "
                f"{'yes' if truth['detected'] else 'NO'} | "
                f"{truth['best_score'] if truth['best_score'] is not None else '-'} | "
                f"{truth['centre_error_m'] if truth['centre_error_m'] is not None else '-'} |")
    lines += [
        "", "## Phantom vehicle, straight ahead", "",
        "| distance | method | injected pts | background removed | off-beam frac | detected | best score | centre err |",
        "|---:|---|---:|---:|---:|:-:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['distance_m']:.0f} m | `{row['method']}` | {row['injected_points']} | "
            f"{row['background_removed']} | {row['off_beam_fraction']:.3f} | "
            f"{'yes' if row['detected'] else 'NO'} | "
            f"{row['best_score'] if row['best_score'] is not None else '-'} | "
            f"{row['centre_error_m'] if row['centre_error_m'] is not None else '-'} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def figure_scores(rows: list[dict], path: Path, *, threshold: float, step: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 11,
                         "axes.titlesize": 13, "axes.titleweight": "bold",
                         "axes.grid": True, "grid.alpha": 0.25,
                         "figure.facecolor": "white", "savefig.bbox": "tight"})
    styles = {"legacy_additive": ("#9aa0a6", "o", "BEFORE - surface sampling + append"),
              "raycast_no_shadow": ("#0b7285", "^", "ray casting, background left whole"),
              "raycast": ("#ff2d55", "s", "AFTER - ray casting + shadow")}
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    for method, (colour, marker, label) in styles.items():
        series = [r for r in rows if r["method"] == method]
        if not series:
            continue
        xs = [r["distance_m"] for r in series]
        ys = [r["best_score"] if r["best_score"] is not None else 0.0 for r in series]
        ax.plot(xs, ys, marker=marker, color=colour, lw=2.2, ms=8, label=label)
        for r, y in zip(series, ys):
            if r["best_score"] is None:
                ax.annotate("no box", (r["distance_m"], 0.0), textcoords="offset points",
                            xytext=(0, 8), ha="center", fontsize=8, color=colour)
            elif not r["detected"]:
                ax.plot([r["distance_m"]], [y], marker="x", color="#1d3557", ms=13, mew=2.2,
                        linestyle="none", zorder=5)
        if method != "raycast_no_shadow":
            # The point count is the explanatory variable: the legacy sampler returns the same
            # number at every range, which no spinning LiDAR does.
            for r in series:
                ax.annotate(f"{r['injected_points']} pts",
                            (r["distance_m"], r["best_score"] or 0.0),
                            textcoords="offset points",
                            xytext=(0, -17 if method == "raycast" else 13),
                            ha="center", fontsize=8.5, color=colour, fontweight="bold")
    ax.axhline(threshold, color="#1d3557", ls="--", lw=1.6,
               label=f"detection threshold {threshold}")
    ax.set_xlabel("phantom distance straight ahead (m)")
    ax.set_ylabel("best car score near the phantom")
    ax.set_ylim(-0.13, 0.92)
    ax.set_title(f"Does the phantom read as a car?  PointPillars (carla-vehicle), frame step {step}")
    ax.plot([], [], marker="x", color="#1d3557", ms=11, mew=2.2, linestyle="none",
            label="below threshold (not detected)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, framealpha=0.0,
              borderaxespad=0.0)
    fig.savefig(path)
    plt.close(fig)


# --- entry point --------------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="recorded run directory (RunLog.read)")
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--mode", choices=["baseline", "sweep", "both"], default="both")
    parser.add_argument("--step", type=int, default=70, help="frame for the injection sweep")
    parser.add_argument("--baseline-steps", type=int, nargs="+", default=[70])
    parser.add_argument("--distances", type=float, nargs="+",
                        default=[5.0, 10.0, 15.0, 20.0, 25.0, 30.0])
    parser.add_argument("--mesh", default=str(DEFAULT_CAR_PLY))
    parser.add_argument("--model", default="pointpillars")
    parser.add_argument("--dataset", default="carla-vehicle")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.3,
                        help="detection decision threshold")
    parser.add_argument("--detector-threshold", type=float, default=0.05,
                        help="score cut inside the detector; below --threshold so that a "
                             "sub-threshold best score is reported rather than no box at all")
    parser.add_argument("--lateral", type=float, default=0.0)
    parser.add_argument("--yaw-deg", type=float, default=180.0)
    parser.add_argument("--num-points", type=int, default=400)
    parser.add_argument("--azimuth-width", type=float, default=90.0)
    parser.add_argument("--near-radius", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--intensity-probe", type=float, default=0.2,
                        help="extra baseline pass with this constant intensity; -1 disables")
    parser.add_argument("--real-vehicle-base-link", type=float, nargs=3, default=None,
                        metavar=("X", "Y", "Z"),
                        help="a known real vehicle's base_link position, added as a baseline "
                             "target (the recording's actor list omits parked scenery)")
    parser.add_argument("--real-vehicle-name", default="real vehicle (recovered pose)")
    parser.add_argument("--ablation", action="store_true",
                        help="add the ray-cast-without-shadow condition")
    return parser


def main(argv: list[str] | None = None) -> int:
    from avsectester.runlog import RunLog

    args = build_arg_parser().parse_args(argv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    log = RunLog.read(Path(args.run))

    steps = sorted(set(args.baseline_steps) | {args.step})
    frames = {s: recover_frame(log, s) for s in steps}
    frame = frames[args.step]
    print(f"frame step {frame.step}: {len(frame.background.xyz)} points, "
          f"sensor origin {np.round(frame.sensor_origin, 3).tolist()} (rms "
          f"{frame.origin_rms_m * 1000:.2f} mm), phi {math.degrees(frame.phi_rad):+.3f} deg "
          f"(sd {frame.phi_sd_deg:.3f} deg), ground z {frame.ground_z_m:.2f} m", flush=True)

    detector = Detector(model=args.model, dataset=args.dataset, gpu=args.gpu,
                        threshold=min(args.detector_threshold, args.threshold))
    try:
        baseline: list[dict] = []
        if args.mode in ("baseline", "both"):
            print("\n== baseline: untouched recorded frames ==", flush=True)
            probe = None if args.intensity_probe < 0 else args.intensity_probe
            known = None
            if args.real_vehicle_base_link is not None:
                known = [{"name": args.real_vehicle_name,
                          "xyz": (np.asarray(args.real_vehicle_base_link, dtype=float)
                                  - frame.sensor_origin).tolist()}]
                print(f"  known real vehicle at base_link "
                      f"{list(args.real_vehicle_base_link)} -> sensor frame "
                      f"{[round(v, 2) for v in known[0]['xyz']]}", flush=True)
            baseline = run_baseline(detector, log,
                                    [frames[s] for s in sorted(args.baseline_steps)],
                                    threshold=args.threshold, intensity_probe=probe,
                                    known_targets=known)
            for row in baseline:
                print(f"  step {row['step']:4d} [{row['intensity']}]: "
                      f"{row['detections_total']} detections, "
                      f"{row['cars_over_threshold']} cars >= {args.threshold}; "
                      f"top scores {row['all_scores']}", flush=True)
                for car in row["cars"]:
                    print(f"    box {car['score']:.3f} {car['type']:>6s} at "
                          f"({car['xyz'][0]:7.2f},{car['xyz'][1]:7.2f}) range {car['range_m']} m",
                          flush=True)
                for truth in row["ground_truth"]:
                    print(f"    GT {truth['actor']} at {truth['range_m']} m -> "
                          f"detected={truth['detected']} score={truth['best_score']} "
                          f"err={truth['centre_error_m']}", flush=True)

        rows: list[dict] = []
        if args.mode in ("sweep", "both"):
            print("\n== phantom sweep ==", flush=True)
            rows = run_sweep(detector, frame, distances=list(args.distances),
                             mesh=Path(args.mesh), threshold=args.threshold,
                             lateral_m=args.lateral, yaw_deg=args.yaw_deg,
                             num_points=args.num_points, seed=args.seed,
                             azimuth_width_deg=args.azimuth_width,
                             near_radius_m=args.near_radius, ablation=args.ablation)
    finally:
        detector.close()

    payload = {
        "run": str(args.run), "step": frame.step, "threshold": args.threshold,
        "sensor_origin_base_link": frame.sensor_origin.tolist(),
        "sensor_origin_range_rms_m": frame.origin_rms_m,
        "azimuth_field_yaw_deg": math.degrees(frame.phi_rad),
        "azimuth_field_yaw_sd_deg": frame.phi_sd_deg,
        "ground_z_m": frame.ground_z_m, "sensor_height_m": frame.sensor_height_m,
        "baseline": baseline, "sweep": rows,
    }
    (outdir / "detector_sweep.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if rows:
        write_table(rows, frame, baseline, outdir / "detector_sweep_table.md",
                    threshold=args.threshold)
        figure_scores(rows, outdir / "fig6_detector_score_vs_distance.png",
                      threshold=args.threshold, step=frame.step)
        print(f"\nwrote {outdir / 'fig6_detector_score_vs_distance.png'}")
        print(f"wrote {outdir / 'detector_sweep_table.md'}")
    print(f"wrote {outdir / 'detector_sweep.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
