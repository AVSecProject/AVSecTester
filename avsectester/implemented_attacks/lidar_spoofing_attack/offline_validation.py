"""Offline single-frame validation of the LiDAR spoofing physical model.

This script checks whether chosen-pattern injected points -- after the physical
constraints of :class:`.physical_model.LidarInjectionModel` -- are enough to trigger a
false-positive vehicle detection from a standalone CARLA PointPillars detector, without
launching the CARLA closed-loop simulator.

It compares three single-frame conditions and prints the vehicle boxes each produces near the
injection pose:

1. **clean**        -- the background cloud alone (control; expect no vehicle there).
2. **ideal**        -- background + candidate fake-vehicle points placed exactly, with no
                       sensor error and no azimuth filtering (an idealized attacker).
3. **injected**     -- background + the same candidates passed through
                       ``LidarInjectionModel.apply`` (azimuthal-coverage filtering plus the
                       per-point inner-frame and once-per-case inter-frame ray-direction
                       error). Intensity is re-attached to the surviving points using the
                       model's own ``spoofable_mask`` so it stays aligned with the dropped set.

Coordinates everywhere are the LiDAR sensor frame: x forward, y left, z up, meters, matching
:class:`avsectester.data_types.PointCloud` and :class:`avsectester.rendering.MeshAsset`.

The detector requires avstack + MMDetection3D + the carla-vehicle PointPillars checkpoint, which
are present only in the Docker ``carla-experiment`` image. Run ``--no-detector`` anywhere to
smoke-test the geometry, model and merge steps (point counts only); run the full comparison
inside Docker. The avstack-dependent construction is confined to :func:`run_detector`, and its
exact constructor/field names should be verified against the avstack version in that image.

Example (inside the carla-experiment container)::

    docker compose run --rm carla-experiment \\
        python -m avsectester.implemented_attacks.lidar_spoofing_attack.offline_validation \\
        --background /data/clean_frame.npy --distance 10 --gpu 0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from avsectester.data_types import PointCloud
from avsectester.rendering import load_mesh_asset

from .physical_model import LidarInjectionConfig, LidarInjectionModel

# The vehicle mesh shipped with the vehicle-insertion attack, reused as the fake object.
DEFAULT_CAR_PLY = (Path(__file__).resolve().parents[1]
                   / "vehicle_insertion_attack" / "models" / "real_car.ply")


# --- background and candidate points ----------------------------------------------------------

def load_background(path: str | None, *, sensor_height_m: float,
                    rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return a clean background cloud as ``(xyz (M, 3) float32, intensity (M,) float32)``.

    ``path`` may be a ``.npy`` array shaped ``(M, 3)`` or ``(M, 4)`` (the fourth column is
    intensity), or a KITTI-style ``.bin`` of flat float32 ``x, y, z, intensity``. With no path a
    synthetic flat ground disk is generated so the pipeline can be smoke-tested without real data.
    """
    if path is None:
        radius = np.sqrt(rng.uniform(4.0, 60.0 ** 2, size=4000))
        angle = rng.uniform(-np.pi, np.pi, size=radius.size)
        xyz = np.stack([radius * np.cos(angle), radius * np.sin(angle),
                        np.full(radius.size, -sensor_height_m)], axis=1)
        intensity = np.full(radius.size, 0.2, dtype=np.float32)
        return xyz.astype(np.float32), intensity

    file = Path(path)
    if file.suffix == ".npy":
        array = np.load(file).astype(np.float32)
    elif file.suffix == ".bin":
        array = np.fromfile(file, dtype=np.float32).reshape(-1, 4)
    else:
        raise ValueError(f"Unsupported background format {file.suffix!r}; use .npy or .bin")
    if array.ndim != 2 or array.shape[1] not in (3, 4):
        raise ValueError("Background cloud must be (M, 3) or (M, 4)")
    xyz = array[:, :3]
    intensity = array[:, 3] if array.shape[1] == 4 else np.full(len(array), 0.2, dtype=np.float32)
    return xyz, intensity.astype(np.float32)


def sample_vehicle_points(ply_path: Path, count: int,
                          rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Area-weighted surface sample of a mesh car into ``(xyz (count, 3), intensity (count,))``.

    The mesh is loaded through the framework's :func:`load_mesh_asset`, so points come back in
    object coordinates (x forward, y left, z up, bottom-centered, meters). A per-point intensity
    is derived from vertex-colour luminance when the mesh carries vertex colours, else a constant;
    it exists mainly to exercise correct intensity alignment downstream.
    """
    asset = load_mesh_asset(ply_path, category="car")
    vertices = np.concatenate([part.vertices for part in asset.parts])
    offset = 0
    faces, luminance = [], []
    for part in asset.parts:
        faces.append(np.asarray(part.faces) + offset)
        if part.vertex_colors is not None:
            luminance.append(np.asarray(part.vertex_colors)[:, :3].mean(axis=1) / 255.0)
        else:
            luminance.append(np.full(len(part.vertices), 0.5))
        offset += len(part.vertices)
    faces = np.concatenate(faces)
    luminance = np.concatenate(luminance)

    triangles = vertices[faces]
    areas = 0.5 * np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    probabilities = areas / areas.sum()
    chosen = rng.choice(len(faces), size=count, p=probabilities)

    u = rng.random(count)
    v = rng.random(count)
    outside = u + v > 1.0
    u[outside], v[outside] = 1.0 - u[outside], 1.0 - v[outside]
    w = 1.0 - u - v
    bary = np.stack([w, u, v], axis=1)[:, :, None]
    chosen_tri = triangles[chosen]
    points = (bary * chosen_tri).sum(axis=1)
    intensity = (bary[:, :, 0] * luminance[faces[chosen]]).sum(axis=1)
    return points.astype(np.float32), intensity.astype(np.float32)


def place(points_obj: np.ndarray, *, distance_m: float, lateral_m: float, yaw_deg: float,
          sensor_height_m: float) -> np.ndarray:
    """Rotate object-frame points by ``yaw_deg`` about z and move them into the sensor frame.

    The object's bottom-centre origin is placed at ``(distance_m, lateral_m)`` ahead of the
    sensor, with its base ``sensor_height_m`` below the sensor (the ground plane).
    """
    yaw = np.radians(yaw_deg)
    rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0.0],
                         [np.sin(yaw), np.cos(yaw), 0.0],
                         [0.0, 0.0, 1.0]])
    translation = np.array([distance_m, lateral_m, -sensor_height_m])
    return points_obj @ rotation.T + translation


# --- physical-model application with intensity alignment --------------------------------------

def apply_injection(model: LidarInjectionModel, candidates: np.ndarray,
                    intensity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(moved_xyz, moved_intensity)`` after the physical constraints.

    ``LidarInjectionModel.apply`` drops points outside the azimuthal window and any point at the
    origin, keeping the survivors in input order. The same ``spoofable_mask`` (and range>0 rule)
    reproduces exactly that keep set, so intensity stays aligned with the moved points without
    relying on array order.
    """
    keep = model.spoofable_mask(candidates) & (np.linalg.norm(candidates, axis=1) > 0.0)
    moved = model.apply(candidates)
    moved_intensity = intensity[keep]
    if len(moved) != len(moved_intensity):  # guards against a model/mask drift
        raise RuntimeError(
            f"spoofable_mask kept {len(moved_intensity)} points but apply returned {len(moved)}; "
            "intensity alignment would be wrong")
    return moved.astype(np.float32), moved_intensity.astype(np.float32)


def merge(background: tuple[np.ndarray, np.ndarray],
          injected: tuple[np.ndarray, np.ndarray]) -> PointCloud:
    """Stack background and injected points into one :class:`PointCloud`."""
    xyz = np.vstack([background[0], injected[0]]).astype(np.float32)
    intensity = np.concatenate([background[1], injected[1]]).astype(np.float32)
    return PointCloud(xyz, intensity)


# --- detector (avstack / PointPillars; Docker only) -------------------------------------------

def run_detector(cloud: PointCloud, *, model: str, dataset: str, gpu: int,
                 threshold: float) -> list[tuple[np.ndarray, float, str]]:
    """Run standalone PointPillars on one cloud; return ``[(center_xyz, score, obj_type), ...]``.

    This is the only avstack-dependent step. It targets avstack's
    ``avstack.modules.perception.object3d.MMDetObjectDetector3D`` and feeds it one LiDAR frame as
    ``(N, 4)`` ``x, y, z, intensity`` in the sensor frame. The LidarData/calibration construction
    and the detection field names below reflect avstack's typical API; verify them against the
    avstack version installed in the carla-experiment image and adjust if its constructor differs.
    """
    from avstack.calibration import LidarCalibration
    from avstack.geometry import GlobalOrigin3D
    from avstack.modules.perception.object3d import MMDetObjectDetector3D
    from avstack.sensors import LidarData

    reference = GlobalOrigin3D
    calibration = LidarCalibration(reference)
    data = np.concatenate(
        [cloud.points, (cloud.intensity if cloud.intensity is not None
                        else np.full(len(cloud.points), 0.2, dtype=np.float32))[:, None]],
        axis=1).astype(np.float32)
    frame = LidarData(timestamp=0.0, frame=0, data=data, calibration=calibration,
                      source_ID=0, source_name="lidar")

    detector = MMDetObjectDetector3D(model=model, dataset=dataset, gpu=gpu, threshold=threshold)
    try:
        # avstack's base __call__ already supplies identifier=self.name to _execute.
        detections = detector(frame, frame=0)
    finally:
        close = getattr(detector, "close", None)
        if callable(close):
            close()

    results: list[tuple[np.ndarray, float, str]] = []
    for detection in detections:
        box = getattr(detection, "data", detection)
        center = None
        for attribute in ("t", "position", "center"):
            value = getattr(box, attribute, None)
            if value is not None:
                center = np.asarray(getattr(value, "x", value), dtype=float).reshape(-1)[:3]
                break
        if center is None:
            continue
        score = float(getattr(detection, "score", getattr(box, "score", float("nan"))))
        obj_type = str(getattr(detection, "obj_type", getattr(box, "obj_type", "unknown")))
        results.append((center, score, obj_type))
    return results


# --- reporting --------------------------------------------------------------------------------

def summarize(name: str, detections: list[tuple[np.ndarray, float, str]],
              target_xyz: np.ndarray, near_radius_m: float) -> None:
    """Print the vehicle detections near ``target_xyz`` for one condition."""
    vehicles = [(center, score, obj_type) for center, score, obj_type in detections
                if obj_type.lower() in {"car", "vehicle", "truck", "bus", "van"}]
    near = [(center, score, obj_type) for center, score, obj_type in vehicles
            if np.linalg.norm(center - target_xyz) <= near_radius_m]
    print(f"\n[{name}] target={np.round(target_xyz, 2).tolist()} "
          f"near_radius={near_radius_m} m")
    print(f"  vehicle detections total: {len(vehicles)}; "
          f"near target: {len(near)}")
    for center, score, obj_type in sorted(near, key=lambda item: -item[1]):
        print(f"    {obj_type:7s} score={score:.3f} "
              f"center={np.round(center, 2).tolist()} "
              f"dist={np.linalg.norm(center - target_xyz):.2f} m")


# --- orchestration ----------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--background", default=None,
                        help="Clean frame .npy (M,3)/(M,4) or KITTI .bin; omit for synthetic")
    parser.add_argument("--car-ply", default=str(DEFAULT_CAR_PLY),
                        help="Vehicle mesh to sample candidate points from")
    parser.add_argument("--num-points", type=int, default=400,
                        help="Candidate points sampled from the mesh surface")
    parser.add_argument("--distance", type=float, default=10.0,
                        help="Forward distance (m) to the injected vehicle centre")
    parser.add_argument("--lateral", type=float, default=0.0, help="Lateral offset (m), +left")
    parser.add_argument("--yaw-deg", type=float, default=180.0,
                        help="Vehicle heading about z (deg); 180 faces the ego")
    parser.add_argument("--sensor-height", type=float, default=1.6,
                        help="LiDAR height above the ground plane (m)")
    parser.add_argument("--azimuth-width", type=float, default=90.0,
                        help="Spoofable window width (deg)")
    parser.add_argument("--azimuth-center", type=float, default=0.0,
                        help="Spoofable window centre azimuth (deg)")
    parser.add_argument("--inner-std", type=float, default=0.10,
                        help="Per-point inner-frame range std (m)")
    parser.add_argument("--inter-std", type=float, default=0.35,
                        help="Once-per-case inter-frame range std (m)")
    parser.add_argument("--seed", type=int, default=0, help="Seed for sampling and the model")
    parser.add_argument("--near-radius", type=float, default=3.0,
                        help="Radius (m) around the target counted as a near detection")
    parser.add_argument("--model", default="pointpillars", help="avstack perception model name")
    parser.add_argument("--dataset", default="carla-vehicle", help="avstack detector dataset")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index for the detector")
    parser.add_argument("--threshold", type=float, default=0.3, help="Detector score threshold")
    parser.add_argument("--no-detector", action="store_true",
                        help="Skip the detector; report point counts only (runs without avstack)")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    rng = np.random.default_rng(args.seed)

    background = load_background(args.background, sensor_height_m=args.sensor_height, rng=rng)
    candidate_obj, candidate_intensity = sample_vehicle_points(
        Path(args.car_ply), args.num_points, rng)
    candidate_xyz = place(candidate_obj, distance_m=args.distance, lateral_m=args.lateral,
                          yaw_deg=args.yaw_deg, sensor_height_m=args.sensor_height)

    config = LidarInjectionConfig(
        inner_frame_std=args.inner_std, inter_frame_std=args.inter_std,
        azimuth_width_deg=args.azimuth_width, azimuth_center_deg=args.azimuth_center)
    model = LidarInjectionModel(config, seed=args.seed)
    injected_xyz, injected_intensity = apply_injection(model, candidate_xyz, candidate_intensity)

    clean = merge(background, (np.empty((0, 3), np.float32), np.empty((0,), np.float32)))
    ideal = merge(background, (candidate_xyz, candidate_intensity))
    injected = merge(background, (injected_xyz, injected_intensity))

    target_xyz = candidate_xyz.mean(axis=0)
    print("=== Offline injection validation ===")
    print(f"background points      : {len(background[0])}")
    print(f"candidate points       : {len(candidate_xyz)}")
    print(f"surviving points       : {len(injected_xyz)} "
          f"(dropped {len(candidate_xyz) - len(injected_xyz)} outside window/at origin)")
    print(f"inter-frame error (m)  : {model.inter_frame_error:+.4f}")

    if args.no_detector:
        print("\n--no-detector: skipping PointPillars. Merged cloud sizes -> "
              f"clean={len(clean.points)}, ideal={len(ideal.points)}, injected={len(injected.points)}")
        return

    for name, cloud in (("clean", clean), ("ideal", ideal), ("injected", injected)):
        detections = run_detector(cloud, model=args.model, dataset=args.dataset,
                                  gpu=args.gpu, threshold=args.threshold)
        summarize(name, detections, target_xyz, args.near_radius)


if __name__ == "__main__":
    main()
