"""Tiny datasets, recorded worlds and geometry shared by public API tests."""
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from avsectester.datasets import FrameReference
from avsectester.datasets.nurec import NuRecDataset
from avsectester.data_types import Control, WorldSnapshot
from avsectester.runlog import RunLog, StepRecord


@pytest.fixture
def nuscenes_root(tmp_path):
    """Three linked samples read by the real nuScenes SDK, including a moving host."""
    pytest.importorskip("nuscenes")
    from PIL import Image
    root = tmp_path / "nuscenes"
    version = root / "v1.0-mini"
    version.mkdir(parents=True)
    tables = {name: [] for name in (
        "category", "attribute", "visibility", "instance", "sensor", "calibrated_sensor",
        "ego_pose", "log", "scene", "sample", "sample_data", "sample_annotation", "map")}
    tables["category"] = [{"token": "car-category", "name": "vehicle.car", "description": "car"}]
    tables["sensor"] = [{"token": "front-sensor", "channel": "CAM_FRONT", "modality": "camera"}]
    tables["calibrated_sensor"] = [{"token": "front-calibration", "sensor_token": "front-sensor",
        "translation": [0., 0., 1.5], "rotation": [.5, -.5, .5, -.5],
        "camera_intrinsic": [[50., 0., 50.], [0., 50., 40.], [0., 0., 1.]]}]
    tables["instance"] = [{"token": "host", "category_token": "car-category",
        "nbr_annotations": 3, "first_annotation_token": "host-0", "last_annotation_token": "host-2"}]
    tables["log"] = [{"token": "log", "logfile": "synthetic", "vehicle": "test", "date_captured": "2020-01-01",
                       "location": "boston-seaport"}]
    tables["scene"] = [{"token": "scene", "name": "synthetic-road", "description": "tiny road",
        "log_token": "log", "nbr_samples": 3, "first_sample_token": "sample-0", "last_sample_token": "sample-2"}]
    for position in range(3):
        previous = lambda prefix: f"{prefix}-{position - 1}" if position else ""
        following = lambda prefix: f"{prefix}-{position + 1}" if position < 2 else ""
        tables["sample"].append({"token": f"sample-{position}", "scene_token": "scene",
            "timestamp": position * 100000, "prev": previous("sample"), "next": following("sample")})
        filename = f"front-{position}.png"
        Image.fromarray(np.full((80, 100, 3), 50 + position, np.uint8)).save(root / filename)
        tables["sample_data"].append({"token": f"image-{position}", "sample_token": f"sample-{position}",
            "ego_pose_token": f"ego-{position}", "calibrated_sensor_token": "front-calibration",
            "timestamp": position * 100000, "fileformat": "png", "is_key_frame": True,
            "filename": filename, "width": 100, "height": 80,
            "prev": previous("image"), "next": following("image")})
        tables["ego_pose"].append({"token": f"ego-{position}", "timestamp": position * 100000,
                                   "translation": [position * .1, 0., 0.], "rotation": [1., 0., 0., 0.]})
        tables["sample_annotation"].append({"token": f"host-{position}", "sample_token": f"sample-{position}",
            "instance_token": "host", "attribute_tokens": [], "visibility_token": "",
            "translation": [8. + position * .2, 0., 1.], "size": [2., 4., 2.], "rotation": [1., 0., 0., 0.],
            "num_lidar_pts": 1, "num_radar_pts": 0, "prev": previous("host"), "next": following("host")})
    Image.fromarray(np.zeros((2, 2), np.uint8)).save(root / "map.png")
    tables["map"] = [{"token": "map", "filename": "map.png", "log_tokens": ["log"]}]
    for name, records in tables.items():
        (version / f"{name}.json").write_text(json.dumps(records))
    return str(root)


@pytest.fixture
def nuscenes_dataset(nuscenes_root):
    from avsectester.datasets.nuscenes import NuScenesDataset
    return NuScenesDataset(nuscenes_root, version="v1.0-mini")


@pytest.fixture
def carla_dataset():
    from avsectester.datasets.carla import CarlaDataset, CarlaRecipe, PrescribedMotion

    recipe = CarlaRecipe({"client": {"map_name": "Town03_Opt"}, "ego": {
        "type": "CarlaMobileActor", "spawn": 0, "vehicle": "vehicle.a"}}, 4, .1,
        {"ego": PrescribedMotion(constant_control=Control(throttle=.2))})
    return CarlaDataset({"scene": recipe})


@pytest.fixture
def nurec_dataset(nurec_usdz_path):
    return NuRecDataset([nurec_usdz_path], time_step=.1)


@pytest.fixture
def make_object_in_front():
    """An opaque rectangular face two metres along the selected camera's optical axis."""
    from avsectester.rendering import ObjectAsset, PlaneSurface

    def make(view):
        surface = PlaneSurface(np.array([[0., -1., 2.], [0., 1., 2.],
                                         [0., 1., 0.], [0., -1., 0.]]),
                               np.full((8, 8, 4), [230, 10, 90, 255], np.uint8))
        asset = ObjectAsset((surface,), (.1, 2., 2.), "stop_sign")
        optical_from_object = np.array([[0., 1., 0., 0.], [0., 0., -1., 1.],
                                        [-1., 0., 0., 2.], [0., 0., 0., 1.]])
        return asset, np.linalg.inv(view.cam_from_world) @ optical_from_object
    return make


@pytest.fixture
def make_actor():
    # The Python 3.12 RunLog job installs only recording dependencies, so collection must not
    # import the shared fakes and their attack and rendering dependencies.
    from tests.fakes import actor_state

    def actor(x=0., y=0., *, z=0., yaw=0., extent=(4., 2., 2.), category="car"):
        return actor_state((x, y, z), yaw=yaw, extent=extent, category=category)
    return actor


@pytest.fixture
def make_log(make_actor):
    def log(velocities, brake=None, *, shift=0., actors=None, detections=()):
        brake = [0.] * len(velocities) if brake is None else brake
        steps = []
        for index, (speed, braking) in enumerate(zip(velocities, brake)):
            pre = WorldSnapshot(index * .1, index, ego_speed=speed,
                                ego=make_actor(index + shift), actors=actors or {})
            post = WorldSnapshot((index + 1) * .1, index + 1, ego_speed=speed,
                                 ego=make_actor(index + 1 + shift), actors=actors or {})
            steps.append(StepRecord(
                index, physical_pre=pre, physical_post=post, detections=detections,
                executed_command=Control(throttle=0. if braking else .5, brake=braking),
            ))
        return RunLog(metadata={"avstack_type": "ConstantAVStack"}, steps=steps, status="completed")
    return log


@pytest.fixture
def segment():
    from avsectester.segments import ScenarioSegment

    return ScenarioSegment("scene", FrameReference("scene", 0, 0, 0.),
                           FrameReference("scene", 3, 3, .3))


@pytest.fixture
def nurec_usdz_path(tmp_path):
    import pyarrow as arrow
    import pyarrow.parquet as parquet

    camera = "camera_front_wide_120fov@scene"
    transforms = []
    for position in range(3):
        pose = np.eye(4)
        pose[:3, 3] = [position * .5, 0., .3]
        transforms.append([pose.tolist(), pose.tolist()])
    rig = {
        "T_world_base": [[0., 0., 1., 6378137.], [1., 0., 0., 0.],
                         [0., 1., 0., 0.], [0., 0., 0., 1.]],
        "lidar_calibrations": {"lidar_gt_top_p128@scene": {
            "logical_sensor_name": "lidar_gt_top_p128",
            "unique_sensor_idx": 0, "sequence_id": "scene",
            "T_sensor_rig": [[1., 0., 0., 1.17], [0., 1., 0., 0.],
                             [0., 0., 1., 1.95], [0., 0., 0., 1.]],
            "lidar_model": {"type": "row-offset-spinning",
                            "parameters": {"spinning_frequency_hz": 10.}},
        }},
        "camera_calibrations": {camera: {
            "camera_model": {"parameters": {"resolution": [16, 12],
                "principal_point": [8, 6], "angle_to_pixeldist_poly": [0, 8],
                "pixeldist_to_angle_poly": [0, .125], "max_angle": 1.5}},
            "T_sensor_rig": [[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 1.5], [0, 0, 0, 1]],
        }},
        "rig_trajectories": [{"sequence_id": "scene", "rig_bbox": {
            "dim": [4., 2., 1.5], "centroid": [.2, 0., .7]},
            "lidars_frame_timestamps_us": {"lidar_gt_top_p128@scene":
                                           [[0, 100000], [100000, 200000], [200000, 300000]]},
            "cameras_frame_timestamps_us": {camera: [[0, 1], [250000, 250001], [500000, 500001]]},
            "cameras_frame_T_rig_worlds": {camera: transforms}}],
    }
    tracks = {"scene": {"tracks_data": {
        "tracks_id": ["host", "brief"], "tracks_label_class": ["automobile", "pedestrian"],
        "tracks_flags": ["CONTROLLABLE", "CONTROLLABLE"],
        "tracks_timestamps_us": [[0, 500000], [200000, 300000]],
        "tracks_poses": [[[8, 0, 1, 0, 0, 0, 1], [10, 0, 1, 0, 0, 1, 0]],
                         [[5, 2, 1, 0, 0, 0, 1], [5, 2, 1, 0, 0, 0, 1]]]},
        "cuboidtracks_data": {"cuboids_dims": [[4, 2, 2], [1, 1, 2]]}}}
    path = tmp_path / "scene.usdz"

    def points(coordinates):
        return [dict(zip(("x", "y", "z"), point)) for point in coordinates]

    def lane(center_y, vehicle_types, use_types=(), speed_limit="25"):
        return {"left_rail": points([(-2, center_y + 2, 0), (4, center_y + 2, 0)]),
                "right_rail": points([(-2, center_y - 2, 0), (4, center_y - 2, 0)]),
                "speed_limit": speed_limit, "vehicle_types": vehicle_types, "use_types": use_types}

    def control(category, y):
        return {"center": {"x": 3., "y": y, "z": 1.5},
                "dimensions": {"x": .1, "y": .8, "z": 1.2},
                "orientation": {"x": 0., "y": 0., "z": 1., "w": 0.}, "category": category}

    layers = {
        "lane": [("lane", lane(0, ["CAR", "BICYCLE"])),
                 ("signal-lane", lane(6, ["CAR"])), ("bike-lane", lane(-6, ["BICYCLE"], speed_limit="0")),
                 ("ambiguous-lane", lane(12, ["CAR"])),
                 ("shoulder-lane", lane(18, ["CAR"], ["SHOULDER_LANE"])),
                 ("parking-lane", lane(-12, ["CAR"], ["PARKING_LANE"])),
                 ("bus-lane", lane(-18, ["BUS"]))],
        "traffic_sign": [("stop", control("TRAFFIC_SIGN_REGULATORY_R1_STOP", 2.)),
            ("no-stopping", control("TRAFFIC_SIGN_REGULATORY_R8_NO_STOPPING_ANYTIME", -10.)),
            ("yield", control("TRAFFIC_SIGN_REGULATORY_R1_YIELD", -4.)),
            ("speed-limit", control("TRAFFIC_SIGN_REGULATORY_R2_SPEED_LIMIT", 2.))],
        "traffic_light": [("light", control("traffic_light", 8.)),
                          ("second-light", control("traffic_light", 14.))],
        "wait_line": [("stop-line", {"category": "STOP", "is_implicit": False,
            "location": points([(3, -2, 0), (3, 2, 0)])}),
            ("signal-line", {"category": "STOP", "is_implicit": False,
                             "location": points([(3, 4, 0), (3, 8, 0)])}),
            ("yield-line", {"category": "STOP", "is_implicit": False,
                            "location": points([(3, -8, 0), (3, -4, 0)])}),
            ("ambiguous-line", {"category": "STOP", "is_implicit": False,
                                "location": points([(3, 10, 0), (3, 14, 0)])}),
            ("unknown-line", {"category": "STOP", "is_implicit": False,
                              "location": points([(3, -14, 0), (3, -10, 0)])}),
            ("unbound-line", {"category": "STOP", "is_implicit": False,
                              "location": points([(2, -14, 0), (2, -10, 0)])}),
            ("implicit-line", {"category": "STOP", "is_implicit": True,
                               "location": points([(2, -2, 0), (2, 2, 0)])}),
            ("unspecified-line", {"category": "STOP", "is_implicit": None,
                                  "location": points([(1, -2, 0), (1, 2, 0)])})],
        "drivable_space": [(None, {"location": None})],
    }
    associations = [
        {"key": {"map_id": "lane", "kind": "SIGN_TO_LANE"},
         "association": {"subjects": ["lane"], "objects": ["stop"]}},
        {"key": {"map_id": "lane", "kind": "WAIT_LINE_TO_LANE"},
         "association": {"subjects": ["lane"], "objects": ["stop-line"]}},
        {"key": {"map_id": "stop-line", "kind": "WAIT_LINE_TO_SIGN"},
         "association": {"subjects": ["stop-line"], "objects": ["stop"]}},
        {"key": {"map_id": "lane", "kind": "RIGHT_LANE"},
         "association": {"subjects": ["lane"], "objects": ["-1"]}},
    ]
    for kind, lane_id, other_id in (
        ("SIGN_TO_LANE", "parking-lane", "no-stopping"), ("SIGN_TO_LANE", "lane", "speed-limit"),
        ("SIGN_TO_LANE", "bike-lane", "yield"), ("LIGHT_TO_LANE", "signal-lane", "light"),
        ("LIGHT_TO_LANE", "ambiguous-lane", "light"),
        ("LIGHT_TO_LANE", "ambiguous-lane", "second-light"),
        ("WAIT_LINE_TO_LANE", "signal-lane", "signal-line"),
        ("WAIT_LINE_TO_LANE", "bike-lane", "yield-line"),
        ("WAIT_LINE_TO_LANE", "ambiguous-lane", "ambiguous-line"),
        ("WAIT_LINE_TO_LANE", "parking-lane", "unknown-line"),
        ("WAIT_LINE_TO_LANE", "lane", "implicit-line"),
        ("WAIT_LINE_TO_LANE", "lane", "unspecified-line"),
    ):
        associations.append({"key": {"map_id": lane_id, "kind": kind},
                             "association": {"subjects": [lane_id], "objects": [other_id]}})

    def mesh_ply(vertices, faces):
        header = (f"ply\nformat ascii 1.0\nelement vertex {len(vertices)}\n"
                  "property float x\nproperty float y\nproperty float z\n"
                  f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
        return header + "\n".join(" ".join(map(str, point)) for point in vertices) + "\n" + "\n".join(
            "3 " + " ".join(map(str, face)) for face in faces) + "\n"

    cube_vertices = [(4, -1, 0), (6, -1, 0), (6, 1, 0), (4, 1, 0),
                     (4, -1, 2), (6, -1, 2), (6, 1, 2), (4, 1, 2)]
    cube_faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
                  (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
                  (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    ground_vertices = [(-20, -20, 0), (20, -20, 0), (20, 20, 0), (-20, 20, 0)]
    opendrive = (Path(__file__).parent / "maps" / "fixtures" / "straight_stop.xodr").read_text()
    opendrive = opendrive.replace("+lon_0=0", "+lon_0=0 +=alt_0=0").replace(
        'max="50" unit="km/h"', 'max="25" unit="mph"',
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("rig_trajectories.json", json.dumps(rig))
        archive.writestr("sequence_tracks.json", json.dumps(tracks))
        archive.writestr("mesh.ply", mesh_ply(cube_vertices, cube_faces))
        archive.writestr("mesh_ground.ply", mesh_ply(ground_vertices, [(0, 1, 2), (0, 2, 3)]))
        archive.writestr("map.xodr", opendrive)
        for layer, values in layers.items():
            rows = [{"key": {"clip_id": "scene", "label_class_id": "test", "map_id": identity},
                     layer: data, "version": 0} for identity, data in values]
            output = arrow.BufferOutputStream()
            parquet.write_table(arrow.Table.from_pylist(rows), output)
            archive.writestr(f"clipgt/{layer}.parquet", output.getvalue().to_pybytes())
        output = arrow.BufferOutputStream()
        parquet.write_table(arrow.Table.from_pylist(associations), output)
        archive.writestr("clipgt/association.parquet", output.getvalue().to_pybytes())
    return str(path)


@pytest.fixture
def nurec_longitudinal_dataset(nurec_usdz_path, tmp_path):
    path = tmp_path / "longitudinal.usdz"
    with zipfile.ZipFile(nurec_usdz_path) as source:
        metadata = json.loads(source.read("rig_trajectories.json"))
        recording = metadata["rig_trajectories"][0]
        camera = next(iter(metadata["camera_calibrations"]))
        timestamps, transforms = [], []
        for position in range(31):
            timestamp = position * 100000
            pose = np.eye(4)
            pose[:3, 3] = [position, 0., .3]
            timestamps.append([timestamp, timestamp + 1])
            transforms.append([pose.tolist(), pose.tolist()])
        recording["cameras_frame_timestamps_us"][camera] = timestamps
        recording["cameras_frame_T_rig_worlds"][camera] = transforms
        with zipfile.ZipFile(path, "w") as target:
            for name in source.namelist():
                target.writestr(name, json.dumps(metadata) if name == "rig_trajectories.json"
                                else source.read(name))
    return NuRecDataset([path], time_step=.1)


@pytest.fixture(params=["pinhole", "ftheta"])
def lens(request):
    """One lens family, with explicit ordinary, cropped and miniature calibrations."""
    from types import SimpleNamespace
    from avsectester.geometry.cameras import FThetaCamera, PinholeCamera
    from tests.fakes import CAMERA

    if request.param == "pinhole":
        return SimpleNamespace(
            camera=CAMERA,
            cropped=PinholeCamera(np.array([[50., 0., 0.], [0., 50., 40.], [0., 0., 1.]]), 100, 80),
            tiny=PinholeCamera(np.array([[1., 0., 1.], [0., 1., 1.], [0., 0., 1.]]), 2, 2),
            offset=10., tiny_offset=1 / 3,
        )
    return SimpleNamespace(
        camera=FThetaCamera(50., 40., (0., 50.), 100, 80, (0., .02), max_angle=1.5),
        cropped=FThetaCamera(0., 40., (0., 50.), 100, 80, (0., .02), max_angle=1.5),
        tiny=FThetaCamera(1., 1., (0., 1.), 2, 2, (0., 1.), max_angle=1.5),
        offset=np.arctan(.2) * 50, tiny_offset=np.arctan(1 / 3),
    )


@pytest.fixture
def camera(lens):
    return lens.camera


@pytest.fixture
def tiny_camera(lens):
    return lens.tiny


@pytest.fixture
def optical_from_world():
    from tests.fakes import CAM_FROM_WORLD

    return CAM_FROM_WORLD.copy()
