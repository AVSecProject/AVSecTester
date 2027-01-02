"""Public Autoware session behavior using Docker and ROS process boundaries."""
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
import yaml

from avsectester.closed_loop.ros_interception.declaration import PoseNoise
from avsectester.closed_loop.simulators.implemented.carla import ExternalDrivingContext
from avsectester.closed_loop.simulators.implemented.carla.autoware import AutowareDrivingSystem
from avsectester.closed_loop.simulators.implemented.carla.autoware.driving_system import DEFAULT_AUTOWARE_IMAGE
from avsectester.closed_loop.simulators.implemented.carla.autoware.container.apply_interception import apply_rewrites
from avsectester.closed_loop.simulators.implemented.carla.autoware.container.apply_parameters import apply_parameters
from tests.fakes import ControllableClock, docker_process_boundary, wait_until


CONTEXT = ExternalDrivingContext("127.0.0.1", 24880, "Town10HD_Opt",
                                 {"x": -1.16, "y": -28.37, "yaw_deg": -.16}, 20)
LIDAR_TOPIC = "/sensing/lidar/top/pointcloud_raw_ex"
RADAR_RAW_TOPIC = "/sensing/radar/front_center/pointcloud_raw"
RADAR_TRACKS_TOPIC = "/sensing/radar/front_center/objects_raw"
RADAR_DETECTED_TOPIC = "/sensing/radar/detected_objects"
RADAR_KIT = "avsectester_sensor_kit"
CAMERA_DETECTIONS_TOPIC = "/perception/object_recognition/detection/rois0"


def autoware_process_boundary(tmp_path, monkeypatch):
    """Fake the Docker daemon, traffic source process and JSON-speaking ROS adapter."""
    extension = tmp_path / "autoware_docker.py"
    extension.write_text(r'''
import json, os, sys
autoware_mode = os.environ.get("DOCKER_AUTOWARE_MODE", "ready")
if args[:2] == ["image", "inspect"]:
    if autoware_mode == "missing-image":
        print("No such image", file=sys.stderr)
        raise SystemExit(1)
    print("id-local-image")
    raise SystemExit(0)
if args[0] == "exec":
    import threading
    import time

    if args[-1].endswith("apply_carla_overrides.py"):
        print("Applied CARLA overrides")
        raise SystemExit(0)
    if any(arg.endswith("/apply_parameters.py") for arg in args):
        print("Applied Autoware parameters")
        raise SystemExit(0)
    if any(arg.endswith("/apply_interception.py") for arg in args):
        print("Applied ROS interception rewrites")
        raise SystemExit(0)
    if args[2:4] == ["test", "-f"]:
        raise SystemExit(int(autoware_mode == "no-predictor-model"))
    interactive = args[1] == "-i"
    identity_index = 1
    while args[identity_index] in {"-i", "-w", "-e"}:
        identity_index += 1 if args[identity_index] == "-i" else 2
    path = locate(args[identity_index])
    if "avsectester.closed_loop.ros_interception.relay" in args:
        import socket
        from avsectester.closed_loop.ros_interception.wire import send_frame
        argv = next(argv for line in calls.read_text().splitlines()
                    if (argv := json.loads(line))[0] == "run"
                    and argv[argv.index("--name") + 1] == path.name)
        mount = next(arg for arg in argv if ",target=/avsectester-run," in arg)
        directory = os.open(mount.split("source=", 1)[1].split(",target=", 1)[0], os.O_DIRECTORY)
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                connection.connect(f"/proc/self/fd/{directory}/interception.sock")
                send_frame(connection, {"kind": "ready"})
                while (current := read(path)) and current["running"]:
                    time.sleep(.05)
        finally:
            os.close(directory)
        raise SystemExit(0)
    if not interactive:
        print("Started an Autoware process", flush=True)
        while (current := read(path)) and current["running"]:
            time.sleep(.05)
        raise SystemExit(0)

    def event(kind, **fields):
        print(json.dumps({"event": kind, **fields}), flush=True)

    def mode_event(mode, available, *, in_transition=False, raw_mode=None,
                   raw_available=None, raw_in_transition=None):
        if "--raw-operation-mode-topic" in args:
            raw = {"mode": mode if raw_mode is None else raw_mode,
                   "stamp": {"sec": 20, "nanosec": 0},
                   "is_autonomous_mode_available": available if raw_available is None else raw_available,
                   "is_in_transition": in_transition if raw_in_transition is None else raw_in_transition}
            event("raw_mode", mode=raw["mode"], in_transition=raw["is_in_transition"], raw=raw)
        event("mode", mode=mode, available=available, in_transition=in_transition)

    event("connected")
    missing_topic = os.environ.get("DOCKER_AUTOWARE_MISSING_TOPIC")
    for index, argument in enumerate(args):
        if argument == "--ready-topic" and args[index + 1] != missing_topic:
            event("sensor_received", topic=args[index + 1])
    event("discovery", initialize=True, autonomous=autoware_mode != "no-adapi",
          goal_subscriber=True)
    mode_event(1, False)
    event("mrm", state=1, behavior=1)
    retries = 0

    def publish_distortion():
        while True:
            event("distortion", name="distortion_corrector", message="missing point time")
            time.sleep(.02)

    for line in sys.stdin:
        command = json.loads(line)
        kind = command["call"]
        request_id = command["id"]
        if kind == "initialize":
            retries += 1
            if autoware_mode == "retry" and retries == 1:
                event("result", id=request_id, success=False, message="GNSS fix unavailable")
                continue
            event("result", id=request_id, success=True)
            event("localization", state=3)
            event("pose", x=-1.425, y=0.0, yaw_rad=0.0)
            if autoware_mode == "distortion":
                threading.Thread(target=publish_distortion, daemon=True).start()
        elif kind == "goal":
            accepted = autoware_mode != "goal-rejected"
            event("result", id=request_id, success=accepted,
                  message="" if accepted else "no route")
            if accepted:
                event("route", state=2)
                if autoware_mode == "interception-mode-disagreement":
                    mode_event(1, True, raw_mode=0, raw_available=False, raw_in_transition=True)
                else:
                    mode_event(1, True)
        elif kind == "engage":
            accepted = autoware_mode != "engage-rejected"
            event("result", id=request_id, success=accepted,
                  message="" if accepted else "mode transition rejected")
            if accepted and autoware_mode != "engage-timeout":
                if autoware_mode == "interception-mode-disagreement":
                    mode_event(1, True, in_transition=True, raw_mode=2, raw_in_transition=False)
                else:
                    mode_event(2, True)
                time.sleep(.05)
                event("route", state=3)
        else:
            raise ValueError(kind)
    raise SystemExit(0)
''')
    state, calls = docker_process_boundary(tmp_path, monkeypatch, extension=extension)

    assets = tmp_path / "assets"
    official = assets / "run"
    official.mkdir(parents=True)
    (official / "carla_traffic_light_state_source.py").write_text(
        "import time\nwhile True:\n    time.sleep(1)\n")
    (official / "autoware_traffic_light_state_publisher.py").touch()
    town = assets / "map_tools/maps/Town10HD"
    town.mkdir(parents=True)
    for filename in ("lanelet2_map.osm", "pointcloud_map.pcd", "map_projector_info.yaml"):
        (town / filename).touch()
    dds = tmp_path / "dds"
    dds.mkdir()
    (dds / "cyclonedds.xml").touch()
    data = tmp_path / "autoware_data"
    data.mkdir()
    options = {"assets_directory": assets, "dds_directory": dds,
               "autoware_data_directory": data, "work_directory": tmp_path / "runs"}
    return state, calls, options


@pytest.fixture()
def boundary(tmp_path, monkeypatch):
    return autoware_process_boundary(tmp_path, monkeypatch)


def _ready(session):
    wait_until(lambda: session.poll(np.eye(4), 20.0))


def _drive_until_arrived(session):
    def arrived():
        session.check()
        return session.report()["arrived"] is not None

    wait_until(arrived)


def test_autoware_start(boundary, monkeypatch):
    state, calls, paths = boundary
    system = AutowareDrivingSystem(gpu=4, ros_domain_id=94, distortion_check_s=0,
                                   launch_arguments={"vehicle_model": "my_vehicle"}, **paths)
    assert system.identity["image"] == DEFAULT_AUTOWARE_IMAGE
    with pytest.raises(ValueError, match="CARLA map_tools"):
        system.start(ExternalDrivingContext("127.0.0.1", 24880, "Town03", CONTEXT.ego_goal, 20))
    clock = ControllableClock()
    clock.install(monkeypatch, AutowareDrivingSystem)
    monkeypatch.setenv("DOCKER_AUTOWARE_MODE", "retry")
    session = system.start(CONTEXT)
    try:
        def first_request_rejected():
            session.poll(np.eye(4), 20.)
            return any(event["event"] == "localization_response" and not event["success"]
                       for event in session.report()["readiness"])

        wait_until(first_request_rejected)
        clock.advance(60.)
        _ready(session)
        report = session.report()
        assert [event["attempt"] for event in report["readiness"]
                if event["event"] == "localization_request"] == [1, 2]
        conditions = ["adapi_ready", "localization_initialized", "localization_check_passed",
                      "distortion_check_passed", "goal_requested", "route_set", "autonomous_available"]
        assert [event["event"] for event in report["readiness"]
                if event["event"] in conditions] == conditions
        assert [event["topic"] for event in report["readiness"]
                if event["event"] == "sensor_received"] == [LIDAR_TOPIC]
        assert session.telemetry()["route_state"] == 2

        docker = [json.loads(line) for line in calls.read_text().splitlines()]
        launch = next(argv for argv in docker if argv[0] == "run")
        assert "--pull=never" in launch
        assert "--stop-signal=SIGKILL" in launch
        assert launch[launch.index("--gpus") + 1] == "device=4"
        assert "ROS_DOMAIN_ID=94" in launch
        assert launch[launch.index("--name") + 1] == report["container_name"]
        assert any("target=/root/autoware_data" in argument for argument in launch)
        assert any("target=/maps/Town10HD,readonly" in argument for argument in launch)
        stack = next(argv for argv in docker if "e2e_simulator.launch.xml" in argv)
        assert {"vehicle_model:=my_vehicle", "sensor_model:=awsim_sensor_kit",
                "perception_mode:=lidar", "rviz:=false", "simulator_type:=carla",
                "launch_simulator_interface:=false", "map_path:=/maps/Town10HD"} <= set(stack)
        adapter = next(argv for argv in docker if "/avsectester-adapter/adapter.py" in argv)
        assert adapter[adapter.index("/avsectester-adapter/adapter.py") + 1:] == [
            "--ready-topic", LIDAR_TOPIC, "sensor_msgs/msg/PointCloud2",
        ]
    finally:
        session.stop()
    assert not list(state.iterdir())
    assert "Applied CARLA overrides" in Path(report["logs"]["last_logs"]).read_text()
    session.stop()


def test_autoware_reports_readiness_failure(boundary, monkeypatch):
    state, _, paths = boundary
    system = AutowareDrivingSystem(gpu=4, ros_domain_id=94, startup_timeout_s=1.5,
                                   distortion_check_s=.5, **paths)
    for mode, error in (
        ("no-adapi", "wait for ADAPI: Startup timed out"),
        ("distortion", "Pointcloud distortion diagnostic"),
    ):
        monkeypatch.setenv("DOCKER_AUTOWARE_MODE", mode)
        session = system.start(CONTEXT)
        try:
            with pytest.raises(RuntimeError, match=error) as failure:
                _ready(session)
            assert "Last ADAPI state:" in str(failure.value)
            assert "Last process logs:" in str(failure.value)
        finally:
            session.stop()
        assert not list(state.iterdir())


def test_autoware_radar_readiness(boundary, monkeypatch):
    state, calls, paths = boundary
    system = AutowareDrivingSystem(
        gpu=0, ros_domain_id=94, distortion_check_s=0, startup_timeout_s=1.5,
        launch_arguments={"sensor_model": RADAR_KIT}, **paths)
    session = system.start(CONTEXT)
    try:
        _ready(session)
        readiness = session.report()["readiness"]
        received = [event["topic"] for event in readiness if event["event"] == "sensor_received"]
        assert received == [LIDAR_TOPIC, RADAR_DETECTED_TOPIC]
        commands = [json.loads(line) for line in calls.read_text().splitlines()]
        adapter = next(argv for argv in commands if "/avsectester-adapter/adapter.py" in argv)
        assert adapter[adapter.index("/avsectester-adapter/adapter.py") + 1:] == [
            "--ready-topic", LIDAR_TOPIC, "sensor_msgs/msg/PointCloud2",
            "--ready-topic", RADAR_DETECTED_TOPIC, "autoware_perception_msgs/msg/DetectedObjects",
        ]
    finally:
        session.stop()
    assert not list(state.iterdir())

    hints = {LIDAR_TOPIC: "Check the ROS domain ID and DDS network",
             RADAR_DETECTED_TOPIC: "Check the radar driver and converter output in the Autoware log"}
    for missing, hint in hints.items():
        monkeypatch.setenv("DOCKER_AUTOWARE_MISSING_TOPIC", missing)
        session = system.start(CONTEXT)
        try:
            with pytest.raises(RuntimeError, match=f"Missing messages on required topics: {missing}") as failure:
                _ready(session)
            assert hint in str(failure.value)
            assert all(other not in str(failure.value) for other in hints.values() if other != hint)
        finally:
            session.stop()
        assert not list(state.iterdir())

    # Radar detections depend on localization, so an earlier startup phase reports its own failure.
    monkeypatch.setenv("DOCKER_AUTOWARE_MISSING_TOPIC", RADAR_DETECTED_TOPIC)
    monkeypatch.setenv("DOCKER_AUTOWARE_MODE", "no-adapi")
    session = system.start(CONTEXT)
    try:
        with pytest.raises(RuntimeError, match="wait for ADAPI: Startup timed out") as failure:
            _ready(session)
        assert RADAR_DETECTED_TOPIC not in str(failure.value)
    finally:
        session.stop()
    assert not list(state.iterdir())


def test_autoware_intercepted_operation_mode(boundary, monkeypatch):
    state, calls, paths = boundary
    topics = ["/system/operation_mode/state", "/control/command/control_cmd"]
    system = AutowareDrivingSystem(
        gpu=0, ros_domain_id=94, distortion_check_s=0,
        modified_topics=topics, **paths)
    assert system.identity["modified_topics"] == sorted(topics)
    monkeypatch.setenv("DOCKER_AUTOWARE_MODE", "interception-mode-disagreement")
    session = system.start(CONTEXT)
    try:
        _ready(session)
        commands = [json.loads(line) for line in calls.read_text().splitlines()]
        stack = next(argv for argv in commands if "e2e_simulator.launch.xml" in argv)
        assert "output_control_cmd:=/avsectester/intercepted/control/command/control_cmd" in stack
        adapter = next(argv for argv in commands if "/avsectester-adapter/adapter.py" in argv)
        assert adapter[-2:] == ["--raw-operation-mode-topic",
                                "/avsectester/intercepted/system/operation_mode/state"]
        ready = session.telemetry()
        assert ready["autonomous_available"] is True
        assert ready["operation_mode_state"]["is_autonomous_mode_available"] is False
        assert (ready["mode"], ready["in_transition"]) == (1, False)
        session.engage()
        _drive_until_arrived(session)
        running = session.telemetry()
        assert (running["mode"], running["in_transition"]) == (2, False)
        assert running["operation_mode_state"]["mode"] == 2
        assert running["operation_mode_state"]["stamp"] == {"sec": 20, "nanosec": 0}
        assert session.report()["engage_confirmation"] is not None
    finally:
        session.stop()
    assert not list(state.iterdir())


def test_autoware_topic_selection(boundary):
    _, _, paths = boundary
    options = {"gpu": 0, "ros_domain_id": 94, **paths}
    default = AutowareDrivingSystem(**options)
    assert default.interception is None
    assert {"modified_topics", "observed_topics", "interception_version"}.isdisjoint(default.identity)
    with pytest.raises(ValueError, match="Unknown modified topics: /arbitrary.*Choose from"):
        AutowareDrivingSystem(modified_topics=["/arbitrary"], **options)
    with pytest.raises(ValueError, match="launch argument 'map_path' is fixed"):
        AutowareDrivingSystem(launch_arguments={"map_path": "/x"}, **options)
    with pytest.raises(ValueError, match=(
            r"Unsupported Autoware sensor_model 'sample_sensor_kit'.*"
            r"avsectester_sensor_kit, awsim_sensor_kit")):
        AutowareDrivingSystem(launch_arguments={"sensor_model": "sample_sensor_kit"}, **options)

    covariance = "/sensing/gnss/pose_with_covariance"
    pose = "/sensing/gnss/pose"
    lidar = "/sensing/lidar/top/pointcloud_raw_ex"
    observed = ["/z_external", "/localization/kinematic_state", pose, lidar]
    system = AutowareDrivingSystem(modified_topics=[covariance], observed_topics=observed, **options)
    assert system.identity["observed_topics"] == sorted(observed)
    assert system.interception is not None
    routed = {topic.name: topic for topic in system.interception.topics}
    assert set(routed) == {covariance, pose}
    assert len(routed[covariance].publishers) == 2
    assert routed[covariance].sensor == "gnss"
    assert routed[pose].passthrough
    assert set(system.interception.observed_sensors) == {(pose, "gnss"), (lidar, "lidar_top")}
    assert routed[covariance].noise is None and "gnss_position_std_m" not in system.identity

    system = AutowareDrivingSystem(modified_topics=[covariance], gnss_position_std_m=.02, **options)
    assert system.interception is not None and system.identity["gnss_position_std_m"] == .02
    noise = {topic.name: topic.noise for topic in system.interception.topics}
    assert noise == {covariance: PoseNoise(.02), pose: None}
    with pytest.raises(ValueError, match="gnss_position_std_m requires"):
        AutowareDrivingSystem(gnss_position_std_m=.02, **options)


def test_autoware_radar_topic_selection(boundary, tmp_path):
    _, _, paths = boundary
    options = {"gpu": 0, "ros_domain_id": 94, **paths}
    topics = [RADAR_RAW_TOPIC, RADAR_TRACKS_TOPIC, RADAR_DETECTED_TOPIC]
    with pytest.raises(ValueError, match=(
            rf"Modified topic {RADAR_RAW_TOPIC} requires sensor_model '{RADAR_KIT}'.*"
            r"'awsim_sensor_kit'")):
        AutowareDrivingSystem(modified_topics=[RADAR_RAW_TOPIC], **options)

    options.update(distortion_check_s=0, launch_arguments={"sensor_model": RADAR_KIT})
    system = AutowareDrivingSystem(modified_topics=topics, **options)
    assert system.identity["interception_version"] == 4
    assert system.interception is not None
    assert {topic.name: (topic.type, topic.publishers, topic.sensor)
            for topic in system.interception.topics} == {
        RADAR_RAW_TOPIC: ("sensor_msgs/msg/PointCloud2",
                          ("/_CREATED_BY_BARE_DDS_APP_/_CREATED_BY_BARE_DDS_APP_",),
                          "radar_front_center"),
        RADAR_TRACKS_TOPIC: ("radar_msgs/msg/RadarTracks",
                             ("/sensing/radar/front_center/carla_radar_driver",), None),
        RADAR_DETECTED_TOPIC: ("autoware_perception_msgs/msg/DetectedObjects",
                               ("/sensing/radar/front_center/radar_tracks_msgs_converter",), None),
    }

    root = tmp_path / "opt/autoware"
    launch = root / "avsectester_sensor_kit_launch/share/avsectester_sensor_kit_launch/launch/radar.launch.xml"
    launch.parent.mkdir(parents=True)
    source = (Path(__file__).resolve().parents[6]
              / "ros/avsectester_sensor_kit_launch/launch/radar.launch.xml").read_text()
    anchors = {
        RADAR_TRACKS_TOPIC: f'<remap from="output/tracks" to="{RADAR_TRACKS_TOPIC}"/>',
        RADAR_DETECTED_TOPIC: f'<arg name="output_detected_objects" default="{RADAR_DETECTED_TOPIC}"/>',
    }
    tracks_only = AutowareDrivingSystem(modified_topics=[RADAR_TRACKS_TOPIC], **options)
    for driving_system, expected_topics in (
        (system, (RADAR_TRACKS_TOPIC, RADAR_DETECTED_TOPIC)),
        (tracks_only, (RADAR_TRACKS_TOPIC,)),
    ):
        session = driving_system.start(CONTEXT)
        try:
            _ready(session)
            spec = Path(session.report()["logs"]["adapter"]).with_name("interception-rewrites.json")
            rewrites = json.loads(spec.read_text())
            assert sorted(edit["topic"] for edit in rewrites) == sorted(expected_topics)

            expected = source
            for topic in expected_topics:
                anchor = anchors[topic]
                assert source.count(anchor) == 1
                expected = expected.replace(anchor, anchor.replace(topic, f"/avsectester/intercepted{topic}"))
            launch.write_text(source)
            apply_rewrites(spec, root)
            rewritten = launch.read_text()
            assert f'<arg name="input/radar_objects" value="{RADAR_TRACKS_TOPIC}"/>' in rewritten
            assert rewritten == expected
        finally:
            session.stop()


PREDICTION_LAUNCH = """<launch>
  <arg name="prediction_model_type" default="map_based" description="prediction model type">
  <arg name="output_topic" value="/perception/object_recognition/objects"/>
  <arg name="output/objects" value="/perception/object_recognition/objects"/>
</launch>
"""


@pytest.mark.parametrize("modified", [False, True])
def test_autoware_neural_predictor(boundary, tmp_path, modified):
    _, calls, paths = boundary
    topic = "/perception/object_recognition/objects"
    system = AutowareDrivingSystem(gpu=0, ros_domain_id=94, distortion_check_s=0, prediction_model="simpl",
                                   modified_topics=[topic] if modified else [], **paths)
    assert system.identity["prediction_model"] == "simpl"
    session = system.start(CONTEXT)
    try:
        _ready(session)
        adapter = next(argv for line in calls.read_text().splitlines()
                       if "/avsectester-adapter/adapter.py" in (argv := json.loads(line)))
        assert topic in adapter  # The first engine build can outlast the other readiness checks.
        spec = Path(session.report()["logs"]["adapter"]).with_name("interception-rewrites.json")
        root = tmp_path / "autoware"
        launch = root / json.loads(spec.read_text())[0]["path"]
        launch.parent.mkdir(parents=True)
        launch.write_text(PREDICTION_LAUNCH)
        apply_rewrites(spec, root)
    finally:
        session.stop()
    expected = PREDICTION_LAUNCH.replace('default="map_based"', 'default="simpl"')
    if modified:
        assert system.interception.topics[0].publishers == (
            "/perception/object_recognition/prediction/simpl",)
        expected = expected.replace(f'"output/objects" value="{topic}"',
                                    f'"output/objects" value="/avsectester/intercepted{topic}"')
    assert launch.read_text() == expected


def test_autoware_neural_predictor_needs_its_model(boundary, monkeypatch):
    _, _, paths = boundary
    monkeypatch.setenv("DOCKER_AUTOWARE_MODE", "no-predictor-model")
    session = AutowareDrivingSystem(gpu=0, ros_domain_id=94, prediction_model="simpl",
                                    **paths).start(CONTEXT)
    try:
        with pytest.raises(RuntimeError, match="simpl.onnx"):
            wait_until(lambda: session.poll(np.eye(4), 20.))
    finally:
        session.stop()
    with pytest.raises(ValueError, match="prediction_model must be one of map_based, simpl"):
        AutowareDrivingSystem(gpu=0, ros_domain_id=94, prediction_model="wayformer", **paths)


def test_autoware_interception_processes(boundary):
    state, calls, paths = boundary
    modified = "/localization/kinematic_state"
    observed = "/system/operation_mode/state"
    system = AutowareDrivingSystem(
        gpu=0, ros_domain_id=94, distortion_check_s=0,
        modified_topics=[modified], observed_topics=[observed], **paths)
    session = system.start(CONTEXT)
    try:
        _ready(session)
        report = session.report()
        directory = Path(report["logs"]["adapter"]).parent
        commands = [json.loads(line) for line in calls.read_text().splitlines()]
        base_uri = "CYCLONEDDS_URI=file:///dds/cyclonedds.xml"
        assert base_uri in next(argv for argv in commands if argv[0] == "run")
        relays = {Path(argv[argv.index("--configuration") + 1]).stem: argv
                  for argv in commands if "avsectester.closed_loop.ros_interception.relay" in argv}
        assert set(relays) == {"interception-forwarding", "interception-observation"}
        assert base_uri + ",<General><AllowMulticast>spdp</AllowMulticast></General>" in relays[
            "interception-forwarding"]
        assert not any(arg.startswith("CYCLONEDDS_URI=") for arg in relays["interception-observation"])
        adapter = next(argv for argv in commands if "/avsectester-adapter/adapter.py" in argv)
        assert "--raw-operation-mode-topic" not in adapter
        assert any("/avsectester-adapter/apply_interception.py" in argv for argv in commands)
        for role, argv in relays.items():
            assert argv[argv.index("--socket") + 1] == "/avsectester-run/interception.sock"
            assert (directory / (role + ".json")).is_file()
    finally:
        session.stop()
    assert not (directory / "interception.sock").exists()
    assert not list(state.iterdir())


def test_autoware_observation_only(boundary):
    state, calls, paths = boundary
    system = AutowareDrivingSystem(
        gpu=0, ros_domain_id=94, distortion_check_s=0,
        modified_topics=[], observed_topics=["/control/command/control_cmd"], **paths,
    )
    session = system.start(CONTEXT)
    try:
        _ready(session)
        commands = [json.loads(line) for line in calls.read_text().splitlines()]
        relay, = (argv for argv in commands if "avsectester.closed_loop.ros_interception.relay" in argv)
        configuration = relay[relay.index("--configuration") + 1]
        assert Path(configuration).stem == "interception-observation"
        assert not any(arg.startswith("CYCLONEDDS_URI=") for arg in relay)
        assert not any(arg.endswith("/apply_interception.py") for argv in commands for arg in argv)
        launch = next(argv for argv in commands if "e2e_simulator.launch.xml" in argv)
        assert not any(arg.startswith("output_control_cmd:=") for arg in launch)
    finally:
        session.stop()
    assert not list(state.iterdir())


def test_apply_interception_rewrites(tmp_path, capsys):
    path = tmp_path / "launch.xml"
    source = ('<remap from="~/output" to="/system/operation_mode/state"/>\n'
              '<remap from="~/input" to="/system/operation_mode/state"/>\n')
    path.write_text(source)
    spec = tmp_path / "interception.json"
    edit = {
        "path": path.name, "topic": "/system/operation_mode/state",
        "original": 'from="~/output" to="/system/operation_mode/state"',
        "replacement": 'from="~/output" to="/avsectester/intercepted/system/operation_mode/state"',
    }
    spec.write_text(json.dumps([edit, {**edit, "topic": "/missing", "original": "different"}]))
    with pytest.raises(ValueError, match="/missing: expected one producer definition"):
        apply_rewrites(spec, tmp_path)
    assert path.read_text() == source
    spec.write_text(json.dumps([edit]))
    apply_rewrites(spec, tmp_path)
    assert path.read_text() == source.replace(edit["original"], edit["replacement"], 1)
    assert edit["replacement"] in capsys.readouterr().out


def test_autoware_engage(boundary, monkeypatch):
    state, _, paths = boundary
    system = AutowareDrivingSystem(gpu=4, ros_domain_id=94, distortion_check_s=0, **paths)
    session = system.start(CONTEXT)
    try:
        _ready(session)
        session.engage()
        _drive_until_arrived(session)
        report = session.report()
        assert report["engage_request"]["sim_time_s"] == 20.0
        assert report["engage_confirmation"]["sim_time_s"] > 20.0
        assert report["arrived"]["sim_time_s"] >= report["engage_confirmation"]["sim_time_s"]
        assert session.telemetry() == {
            "mode": 2, "autonomous_available": True, "in_transition": False,
            "localization_state": 3, "route_state": 3, "mrm_state": 1, "mrm_behavior": 1,
        }
    finally:
        session.stop()

    monkeypatch.setenv("DOCKER_AUTOWARE_MODE", "engage-rejected")
    session = system.start(CONTEXT)
    try:
        _ready(session)
        session.engage()
        with pytest.raises(RuntimeError, match="Autonomous mode request rejected"):
            _drive_until_arrived(session)
    finally:
        session.stop()
    assert not list(state.iterdir())

    monkeypatch.setenv("DOCKER_AUTOWARE_MODE", "engage-timeout")
    system = AutowareDrivingSystem(gpu=4, ros_domain_id=94, distortion_check_s=0,
                                   engage_timeout_s=.2, **paths)
    session = system.start(CONTEXT)
    try:
        _ready(session)
        session.engage()
        for _ in range(3):
            session.check()
        with pytest.raises(RuntimeError, match="simulation-time deadline"):
            session.check()
    finally:
        session.stop()


def test_autoware_check_detects_exit(boundary):
    state, _, paths = boundary
    system = AutowareDrivingSystem(gpu=4, ros_domain_id=94, distortion_check_s=0, **paths)
    session = system.start(CONTEXT)
    try:
        _ready(session)
        session.engage()
        _drive_until_arrived(session)
        subprocess.run(["docker", "stop", session.report()["container_name"]], check=True)
        with pytest.raises(RuntimeError, match="exited"):
            wait_until(session.check)
    finally:
        session.stop()
    assert not list(state.iterdir())


def test_autoware_camera_fusion(boundary):
    state, calls, paths = boundary
    parameters = {"perception/fusion.param.yaml": {"rois_timestamp_offsets": [0.0]}}
    system = AutowareDrivingSystem(
        gpu=0, ros_domain_id=94, distortion_check_s=0, parameters=parameters,
        launch_arguments={"perception_mode": "camera_lidar_fusion"}, **paths)
    assert system.identity["parameters"] == parameters
    session = system.start(CONTEXT)
    try:
        _ready(session)
        received = [event["topic"] for event in session.report()["readiness"]
                    if event["event"] == "sensor_received"]
        assert received == [LIDAR_TOPIC, CAMERA_DETECTIONS_TOPIC]
        commands = [json.loads(line) for line in calls.read_text().splitlines()]
        assert any("/avsectester-adapter/apply_parameters.py" in argv for argv in commands)
    finally:
        session.stop()
    assert not list(state.iterdir())


@pytest.mark.parametrize("parameters", [
    pytest.param({"/etc/fusion.param.yaml": {"a": 1}}, id="absolute-path"),
    pytest.param({"../fusion.param.yaml": {"a": 1}}, id="parent-path"),
    pytest.param({"fusion.param.yaml": {}}, id="no-parameter"),
])
def test_autoware_rejects_invalid_parameters(boundary, parameters):
    with pytest.raises(ValueError, match="Autoware parameter file"):
        AutowareDrivingSystem(gpu=0, ros_domain_id=94, parameters=parameters, **boundary[2])


def test_apply_parameters(tmp_path):
    config = tmp_path / "autoware_launch/share/autoware_launch/config"
    config.mkdir(parents=True)
    file = config / "fusion.param.yaml"
    file.write_text("/**:\n  ros__parameters:\n    offsets: [0.1]\n    nested: {keep: 1, change: 2}\n")
    specification = tmp_path / "parameters.json"
    specification.write_text(json.dumps(
        {"fusion.param.yaml": {"offsets": [0.0], "nested.change": 3}}))
    apply_parameters(specification, tmp_path)
    assert yaml.safe_load(file.read_text())["/**"]["ros__parameters"] == {
        "offsets": [0.0], "nested": {"keep": 1, "change": 3}}
    specification.write_text(json.dumps({"fusion.param.yaml": {"missing": 1}}))
    with pytest.raises(ValueError, match="no parameter 'missing'"):
        apply_parameters(specification, tmp_path)
