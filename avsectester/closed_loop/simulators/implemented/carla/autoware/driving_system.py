"""Own an Autoware process group and run ADAPI readiness checks for each CARLA run."""
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import re
import selectors
import subprocess
import sys
from threading import Event, Thread
import time
from types import MappingProxyType
from typing import Any
import uuid

import numpy as np

import avsectester
from avsectester.closed_loop.docker_containers import launch_container, stop_container
from avsectester.closed_loop.ros_interception.channel import RelayChannel
from avsectester.closed_loop.ros_interception.declaration import InterceptionDeclaration, PoseNoise, private_topic
from avsectester.closed_loop.simulators.implemented.carla.external_driving_system import (
    ExternalDrivingContext,
    ExternalDrivingSession,
)
from avsectester.closed_loop.simulators.messages import MessageChannel
from avsectester.validation import (
    require_nonnegative_integer,
    require_nonnegative_number,
    require_positive_number,
)

from .container.apply_carla_overrides import OVERRIDE_VERSION
from .interception import (
    INTERCEPTION_VERSION, OPERATION_MODE_TOPIC, PREDICTION_MODELS, ReadinessTopic,
    interception_declaration, launch_changes, readiness_topics, validate_topics,
)


DEFAULT_AUTOWARE_IMAGE = (
    "ghcr.io/autowarefoundation/autoware@sha256:1db2988caa5dc5bae41548a8d556d0b57f55eb4dd63685426d94fd9c7a786034"
)
"""Pinned default image for hosted Autoware."""
_DEFAULT_LAUNCH = {
    "vehicle_model": "sample_vehicle",
    "sensor_model": "awsim_sensor_kit",
    "perception_mode": "lidar",
}
_FIXED_LAUNCH = {"simulator_type": "carla", "launch_simulator_interface": "false", "rviz": "false"}
_MOUNTED_DDS = "/dds"
_CYCLONEDDS_URI = f"file://{_MOUNTED_DDS}/cyclonedds.xml"
_UNICAST_DDS_URI = f"{_CYCLONEDDS_URI},<General><AllowMulticast>spdp</AllowMulticast></General>"
_MOUNTED_ADAPTER = "/avsectester-adapter"
_MOUNTED_RUN = "/avsectester-run"
_SIMPL_MODEL = "/root/autoware_data/ml_models/simpl_prediction/simpl.onnx"
_MOUNTED_PUBLISHER = "/avsectester-publisher.py"
# The relay runs as a module of the read-only framework package, which imports only NumPy.
_MOUNTED_SOURCE = "/avsectester-src"
_RELAY_MODULE = "avsectester.closed_loop.ros_interception.relay"
_RELAY_SOCKET = "interception.sock"
_REWRITE_SPEC = "interception-rewrites.json"
_PARAMETER_SPEC = "parameters.json"
_SETUP = (
    'for s in /opt/autoware/setup.bash /opt/ros/*/setup.bash; do '
    '[ -f "$s" ] && source "$s" && break; done; exec "$@"'
)
_DOCKER_TIMEOUT_S = 10.0
# Autoware rejects requests until its LiDAR pipeline has loaded. Engine builds on a first launch
# delay this by minutes.
# The first request often fails because no LiDAR scan has arrived yet.
_LOCALIZATION_ATTEMPTS = 120
_LOCALIZATION_RETRY_S = 2.0
# A goal published as DDS discovery completes can be lost. Republishing before engagement
# only replaces the route with the same one.
_GOAL_RETRY_S = 5.0
_REAR_AXLE_OFFSET_M = 1.425
_LOCALIZATION_INITIALIZED = 3
_ROUTE_SET = 2
_ROUTE_ARRIVED = 3
_MODE_AUTONOMOUS = 2


class AutowareDrivingSystem:
    """Host a local Autoware image as a separate container for each CARLA run.

    The assets, DDS and work directories must be visible under the same paths to the
    experiment and Docker host. The writable model directory is a Docker host path.
    Modified topics redirect supported producers. Observed topics are read on their public
    names. Both options default to empty.
    """

    def __init__(
        self, *, gpu: int, ros_domain_id: int, autoware_data_directory: str | Path,
        assets_directory: str | Path, dds_directory: str | Path, work_directory: str | Path,
        image: str = DEFAULT_AUTOWARE_IMAGE,
        launch_arguments: Mapping[str, str | int | float | bool] | None = None,
        startup_timeout_s: float = 300.0, engage_timeout_s: float = 10.0,
        localization_tolerance_m: float = 0.5, localization_tolerance_deg: float = 5.0,
        distortion_check_s: float = 12.0, modified_topics: Sequence[str] = (),
        observed_topics: Sequence[str] = (),
        parameters: Mapping[str, Mapping[str, Any]] | None = None,
        prediction_model: str = "map_based", gnss_position_std_m: float | None = None,
    ) -> None:
        """Configure the Autoware image, host mounts, launch arguments and readiness checks.

        ``parameters`` maps a file below ``autoware_launch/config`` to new values for its
        existing ROS parameters. Dots in a parameter name select nested parameters.

        ``prediction_model`` selects how Autoware predicts other road users: ``map_based`` is its
        rule-based default and ``simpl`` its neural network.

        ``gnss_position_std_m`` gives each axis of CARLA's exact GNSS position Gaussian noise and
        reports the matching covariance. Autoware cannot fuse a GNSS pose with zero covariance.
        """
        require_nonnegative_integer(gpu, "gpu")
        require_nonnegative_integer(ros_domain_id, "ros_domain_id")
        if ros_domain_id > 232:
            raise ValueError("ros_domain_id must be between 0 and 232")
        require_positive_number(startup_timeout_s, "startup_timeout_s")
        require_positive_number(engage_timeout_s, "engage_timeout_s")
        require_nonnegative_number(localization_tolerance_m, "localization_tolerance_m")
        require_nonnegative_number(localization_tolerance_deg, "localization_tolerance_deg")
        require_nonnegative_number(distortion_check_s, "distortion_check_s")
        if not isinstance(image, str) or not image.strip() or image.startswith("-"):
            raise ValueError("image must be a nonempty Docker image reference")
        if prediction_model not in PREDICTION_MODELS:
            raise ValueError(f"prediction_model must be one of {', '.join(PREDICTION_MODELS)}")
        self.prediction_model = prediction_model
        arguments = dict(_DEFAULT_LAUNCH)
        for key, value in (launch_arguments or {}).items():
            if key in _FIXED_LAUNCH or key == "map_path":
                raise ValueError(f"Autoware launch argument {key!r} is fixed")
            if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                raise ValueError(f"Invalid Autoware launch argument: {key!r}")
            if not isinstance(value, (str, int, float, bool)):
                raise ValueError(f"Autoware launch argument {key!r} must be a scalar")
            arguments[key] = str(value).lower() if isinstance(value, bool) else str(value)
        self.image, self.gpu, self.ros_domain_id = image, gpu, ros_domain_id
        # The daemon, rather than the experiment container, resolves the host-only model mount.
        self.autoware_data_directory = Path(autoware_data_directory).absolute()
        self.assets_directory = Path(assets_directory).resolve()
        self.dds_directory = Path(dds_directory).resolve()
        self.work_directory = Path(work_directory).resolve()
        self.launch_arguments = MappingProxyType(arguments)
        self.startup_timeout_s, self.engage_timeout_s = startup_timeout_s, engage_timeout_s
        self.localization_tolerance_m = localization_tolerance_m
        self.localization_tolerance_deg = localization_tolerance_deg
        self.distortion_check_s = distortion_check_s
        sensor_model = arguments["sensor_model"]
        self._readiness_topics = readiness_topics(
            sensor_model, arguments["perception_mode"], prediction_model)
        self.parameters = _validated_parameters(parameters or {})
        self.modified_topics, self.observed_topics = validate_topics(
            modified_topics, observed_topics, sensor_model)
        self._interception = interception_declaration(
            self.modified_topics, self.observed_topics, prediction_model,
            None if gnss_position_std_m is None else PoseNoise(gnss_position_std_m))
        self.gnss_position_std_m = gnss_position_std_m
        _, intercepted_arguments = launch_changes(self.modified_topics, prediction_model)
        conflict = self.launch_arguments.keys() & intercepted_arguments.keys()
        if conflict:
            raise ValueError(f"Interception supplies Autoware launch argument {sorted(conflict)[0]!r}")

    @property
    def carla_publishes_tf(self) -> bool:
        """Disable CARLA's transforms as in the official `autoware_demo.py`."""
        return False

    @property
    def identity(self) -> dict[str, Any]:
        """Return result-affecting Autoware settings for preparation compatibility."""
        identity = {
            "image": self.image,
            "launch_arguments": dict(self.launch_arguments),
            "override_version": OVERRIDE_VERSION,
            "startup_timeout_s": self.startup_timeout_s,
            "engage_timeout_s": self.engage_timeout_s,
            "localization_tolerance_m": self.localization_tolerance_m,
            "localization_tolerance_deg": self.localization_tolerance_deg,
            "distortion_check_s": self.distortion_check_s,
        }
        if self.parameters:
            identity["parameters"] = self.parameters
        if self.prediction_model != "map_based":
            identity["prediction_model"] = self.prediction_model
        if self.gnss_position_std_m is not None:
            identity["gnss_position_std_m"] = self.gnss_position_std_m
        if self._interception is not None:
            identity.update(modified_topics=list(self.modified_topics),
                            observed_topics=list(self.observed_topics),
                            interception_version=INTERCEPTION_VERSION)
        return identity

    @property
    def interception(self) -> InterceptionDeclaration | None:
        """Return the selected ROS topic stages and their routing requirements."""
        return self._interception

    def start(self, context: ExternalDrivingContext) -> ExternalDrivingSession:
        """Start one Autoware session asynchronously and return its readiness interface."""
        town = context.map_name.rsplit("/", 1)[-1].removesuffix("_Opt")
        if town != "Town10HD":
            raise ValueError(f"Autoware has no map for {town!r}. "
                             "Generate the Autoware map with CARLA map_tools first.")
        return _AutowareSession(self, context, town)


def _validated_parameters(
    parameters: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Return a detached copy that JSON can carry into the container."""
    for name, values in parameters.items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or path.suffix != ".yaml":
            raise ValueError(f"Autoware parameter file must be a relative YAML path: {name!r}")
        if not isinstance(values, Mapping) or not values:
            raise ValueError(f"Autoware parameter file {name!r} needs at least one parameter")
    return json.loads(json.dumps({name: dict(values) for name, values in parameters.items()},
                                 allow_nan=False))


def _exec(arguments: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["docker", *arguments], text=True, capture_output=True, check=False,
                          timeout=_DOCKER_TIMEOUT_S)


def _require_success(result: subprocess.CompletedProcess[str], message: str) -> None:
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"{message}: {detail or 'Docker command failed'}")


def _mount(source: Path, destination: str, *, writable: bool = False) -> list[str]:
    if "," in str(source):
        raise ValueError(f"Docker bind mount paths must not contain commas: {source}")
    mode = "" if writable else ",readonly"
    return ["--mount", f"type=bind,source={source},target={destination}{mode}"]


def _tail(path: Path, count: int) -> str:
    if not path.is_file():
        return ""
    with path.open("rb") as stream:
        position = stream.seek(0, os.SEEK_END)
        suffix = b""
        while position and suffix.count(b"\n") <= count:
            size = min(position, 8192)
            position -= size
            stream.seek(position)
            suffix = stream.read(size) + suffix
    return "\n".join(suffix.decode(errors="replace").splitlines()[-count:])


class _AutowareProcessGroup:
    """Own one Autoware container and its processes. A worker thread runs their I/O."""

    def __init__(self, system: AutowareDrivingSystem, context: ExternalDrivingContext,
                 town: str) -> None:
        self.system, self.context, self.town = system, context, town
        self.name = f"avsectester-autoware-{os.getuid()}-{uuid.uuid4().hex[:8]}"
        self.directory = system.work_directory / self.name
        self.logs = {key: self.directory / filename for key, filename in {
            "overrides": "overrides.log", "traffic_source": "traffic-source.log",
            "autoware": "autoware.log", "traffic_publisher": "traffic-publisher.log",
            "adapter": "adapter.log", "adapter_events": "adapter-events.jsonl",
            "last_logs": "last-logs.txt",
        }.items()}
        self.events: Queue[dict[str, Any]] = Queue()
        self.commands: Queue[dict[str, Any]] = Queue()
        self.close_requested = Event()
        self.cleanup_error: Exception | None = None
        self.recent_logs = ""
        self._created_directory = False
        self._processes: dict[str, subprocess.Popen[bytes]] = {}
        self._identity: str | None = None
        declaration = system.interception
        self._relay_configurations = (
            declaration.relay_configurations(startup_timeout_s=system.startup_timeout_s)
            if declaration is not None else []
        )
        self.interception_channel: RelayChannel | None = None
        if self._relay_configurations:
            self.directory.mkdir(parents=True, exist_ok=False)
            self._created_directory = True
            self.interception_channel = RelayChannel(self.directory / _RELAY_SOCKET,
                                                     relay_count=len(self._relay_configurations))
            for configuration in self._relay_configurations:
                role = configuration["role"]
                self.logs[f"interception_{role}"] = self.directory / f"interception-{role}.log"
        self._thread = Thread(target=self._run, name=self.name, daemon=True)
        self._thread.start()

    def _launch(self) -> None:
        system = self.system
        if not self._created_directory:
            self.directory.mkdir(parents=True, exist_ok=False)
            self._created_directory = True
        map_directory = system.assets_directory / "map_tools" / "maps" / self.town
        source = system.assets_directory / "run" / "carla_traffic_light_state_source.py"
        publisher = system.assets_directory / "run" / "autoware_traffic_light_state_publisher.py"
        lanelet = map_directory / "lanelet2_map.osm"
        for asset in (source, publisher, lanelet, map_directory / "pointcloud_map.pcd",
                      map_directory / "map_projector_info.yaml",
                      system.dds_directory / "cyclonedds.xml"):
            if not asset.is_file():
                raise FileNotFoundError(f"Missing Autoware input: {asset}")
        _require_success(_exec(["image", "inspect", system.image]),
                         f"Autoware image {system.image} must be present locally")
        if self.close_requested.is_set():
            return
        mounted_map = f"/maps/{self.town}"
        adapter_directory = Path(__file__).resolve().parent / "container"
        relay_mount: list[str] = []
        if system.interception is not None:
            package = Path(avsectester.__file__).resolve().parent
            relay_mount = _mount(package, f"{_MOUNTED_SOURCE}/{package.name}")
        command = [
            "docker", "run", "--pull=never", "-d", "--name", self.name,
            # The main process only sleeps and ignores SIGTERM, which would delay every stop by 10 s.
            "--stop-signal=SIGKILL",
            "--network", "host", "--gpus", f"device={system.gpu}",
            "-e", "RMW_IMPLEMENTATION=rmw_cyclonedds_cpp",
            "-e", f"CYCLONEDDS_URI={_CYCLONEDDS_URI}",
            "-e", f"ROS_DOMAIN_ID={system.ros_domain_id}",
            *_mount(system.dds_directory, _MOUNTED_DDS),
            *_mount(map_directory, mounted_map),
            *_mount(publisher, _MOUNTED_PUBLISHER),
            *_mount(adapter_directory, _MOUNTED_ADAPTER),
            *_mount(self.directory, _MOUNTED_RUN),
            *_mount(system.autoware_data_directory, "/root/autoware_data", writable=True),
            *relay_mount,
            "--entrypoint", "bash", system.image, "-c", "sleep infinity",
        ]
        self._identity = launch_container(command, name=self.name)
        self.events.put({"event": "milestone", "name": "container_started"})
        if self.close_requested.is_set():
            return
        override = _exec(["exec", self._identity, "python3",
                          f"{_MOUNTED_ADAPTER}/apply_carla_overrides.py"])
        self.logs["overrides"].write_text(override.stdout + override.stderr)
        _require_success(override, "Applying CARLA configuration overrides failed")
        if system.parameters:
            (self.directory / _PARAMETER_SPEC).write_text(json.dumps(system.parameters))
            applied = _exec(["exec", self._identity, "python3",
                             f"{_MOUNTED_ADAPTER}/apply_parameters.py",
                             f"{_MOUNTED_RUN}/{_PARAMETER_SPEC}"])
            with self.logs["overrides"].open("a") as log:
                log.write(applied.stdout + applied.stderr)
            _require_success(applied, "Applying Autoware parameters failed")
        if system.prediction_model == "simpl":
            _require_success(_exec(["exec", self._identity, "test", "-f", _SIMPL_MODEL]),
                             "The neural predictor requires ml_models/simpl_prediction/simpl.onnx "
                             "below autoware_data_directory")
        launch_arguments = self._rewrite_launch_files()
        self.events.put({"event": "milestone", "name": "overrides_applied"})
        if self.close_requested.is_set():
            return

        launch = {**system.launch_arguments, **_FIXED_LAUNCH, "map_path": mounted_map}
        adapter = ["python3", "-u", f"{_MOUNTED_ADAPTER}/adapter.py"]
        for topic in system._readiness_topics:
            adapter.extend(("--ready-topic", topic.name, topic.type))
        if system.interception is not None:
            launch.update(launch_arguments)
            self._launch_relays()
            if OPERATION_MODE_TOPIC in system.modified_topics:
                adapter.extend(("--raw-operation-mode-topic", private_topic(OPERATION_MODE_TOPIC)))
        signal_file = "traffic_light_states.json"
        self._process("traffic_source", [sys.executable, "-I", "-u", str(source),
                      "--host", self.context.host, "--port", str(self.context.port),
                      "--map", str(lanelet), "--output", str(self.directory / signal_file)])
        self._process("autoware", self._container_command([
            "ros2", "launch", "autoware_launch", "e2e_simulator.launch.xml",
            *(f"{key}:={value}" for key, value in launch.items()),
        ]))
        self._process("traffic_publisher", self._container_command([
            "python3", "-u", _MOUNTED_PUBLISHER, "--input", f"{_MOUNTED_RUN}/{signal_file}",
        ]))
        self._process("adapter", self._container_command(adapter, interactive=True), interactive=True)

    def _rewrite_launch_files(self) -> dict[str, str]:
        """Select the predictor and redirect modified topics. Return the added launch arguments."""
        identity = self._identity
        assert identity is not None
        edits, arguments = launch_changes(self.system.modified_topics, self.system.prediction_model)
        if edits:
            (self.directory / _REWRITE_SPEC).write_text(json.dumps(edits))
            rewrite = _exec(["exec", identity, "python3", f"{_MOUNTED_ADAPTER}/apply_interception.py",
                             f"{_MOUNTED_RUN}/{_REWRITE_SPEC}"])
            log = self.directory / "interception-overrides.log"
            self.logs["interception_overrides"] = log
            log.write_text(rewrite.stdout + rewrite.stderr)
            _require_success(rewrite, "Applying Autoware launch overrides failed")
        return arguments

    def _launch_relays(self) -> None:
        for configuration in self._relay_configurations:
            role = configuration["role"]
            filename = f"interception-{role}.json"
            (self.directory / filename).write_text(json.dumps(configuration))
            environment = {"CYCLONEDDS_URI": _UNICAST_DDS_URI} if role == "forwarding" else None
            self._process(f"interception_{role}", self._container_command([
                "python3", "-u", "-m", _RELAY_MODULE,
                "--socket", f"{_MOUNTED_RUN}/{_RELAY_SOCKET}",
                "--configuration", f"{_MOUNTED_RUN}/{filename}",
            ], workdir=_MOUNTED_SOURCE, environment=environment))

    def _container_command(self, command: list[str], *, interactive: bool = False,
                           workdir: str | None = None,
                           environment: Mapping[str, str] | None = None) -> list[str]:
        identity = self._identity
        assert identity is not None
        args = ["docker", "exec"]
        if interactive:
            args += ["-i", "-e", "RCUTILS_LOGGING_USE_STDOUT=0"]
        if workdir is not None:
            args += ["-w", workdir]
        for key, value in (environment or {}).items():
            args += ["-e", f"{key}={value}"]
        return [*args, identity, "bash", "-c", _SETUP, "avsectester-autoware", *command]

    def _process(self, name: str, command: list[str], *, interactive: bool = False) -> None:
        with self.logs[name].open("wb") as log:
            self._processes[name] = subprocess.Popen(
                command, stdin=subprocess.PIPE if interactive else subprocess.DEVNULL,
                stdout=subprocess.PIPE if interactive else log,
                stderr=log if interactive else subprocess.STDOUT,
            )
        self.events.put({"event": "milestone", "name": f"{name}_started"})

    def _tail_logs(self, count: int) -> str:
        return "\n".join(f"{self.logs[name].name}:\n{content}"
                         for name in ("overrides", "autoware", "traffic_source",
                                      "traffic_publisher", "adapter",
                                      "interception_overrides", "interception_forwarding",
                                      "interception_observation")
                         if name in self.logs and (content := _tail(self.logs[name], count)))

    def _check_processes(self) -> None:
        for name, process in self._processes.items():
            status = process.poll()
            if status is not None:
                raise RuntimeError(f"{name} process exited with status {status}")

    def _communicate(self) -> None:
        adapter = self._processes["adapter"]
        assert adapter.stdin is not None and adapter.stdout is not None
        identity = self._identity
        assert identity is not None
        pending = b""
        inspected = time.monotonic()
        with selectors.DefaultSelector() as selector, self.logs["adapter_events"].open("wb") as log:
            selector.register(adapter.stdout, selectors.EVENT_READ)
            while not self.close_requested.is_set():
                self._check_processes()
                if time.monotonic() >= inspected + 1:
                    state = _exec(["inspect", "--format", "{{.State.Running}}", identity])
                    if state.returncode or state.stdout.strip() != "true":
                        raise RuntimeError(f"Autoware container {self.name} exited")
                    self.recent_logs = self._tail_logs(12)
                    inspected = time.monotonic()
                try:
                    command = self.commands.get_nowait()
                except Empty:
                    pass
                else:
                    adapter.stdin.write((json.dumps(command, allow_nan=False) + "\n").encode())
                    adapter.stdin.flush()
                if not selector.select(.05):
                    continue
                data = os.read(adapter.stdout.fileno(), 65536)
                if not data:
                    raise RuntimeError("Autoware adapter closed its event stream")
                log.write(data)
                log.flush()
                lines = (pending + data).split(b"\n")
                pending = lines.pop()
                for line in lines:
                    self.events.put(json.loads(line))

    def _cleanup(self) -> None:
        errors: list[str] = []
        identity = self._identity
        if self._created_directory:
            try:
                tails = self._tail_logs(200)
                if identity:
                    try:
                        daemon_logs = _exec(["logs", "--tail", "200", identity])
                    except (OSError, subprocess.TimeoutExpired) as error:
                        tails += f"\nUnable to collect Docker logs: {error}"
                    else:
                        tails += f"\nDocker logs:\n{daemon_logs.stdout}{daemon_logs.stderr}"
                self.logs["last_logs"].write_text(tails)
            except Exception as error:
                errors.append(f"Saving Autoware logs: {error}")
        if identity is not None:
            try:
                state = _exec(["inspect", identity])
                if not state.returncode or "No such" not in state.stderr:
                    stop_container(identity)
            except Exception as error:
                errors.append(f"Removing Autoware container {identity}: {error}")
        for name, process in self._processes.items():
            try:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=3)
            except Exception as error:
                errors.append(f"Stopping {name}: {error}")
            finally:
                if process.stdin is not None:
                    try:
                        process.stdin.close()
                    except BrokenPipeError:
                        pass
                if process.stdout is not None:
                    process.stdout.close()
        if self.interception_channel is not None:
            try:
                self.interception_channel.close()
            except Exception as error:
                errors.append(f"Closing ROS interception channel: {error}")
        if errors:
            self.cleanup_error = RuntimeError("\n".join(errors))

    def _run(self) -> None:
        try:
            self._launch()
            if not self.close_requested.is_set():
                self._communicate()
        except Exception as error:
            if not self.close_requested.is_set():
                if self._created_directory:
                    try:
                        self.recent_logs = self._tail_logs(12)
                    except OSError as log_error:
                        self.recent_logs = f"Unable to read process logs: {log_error}"
                self.events.put({"event": "failure", "message": str(error)})
        finally:
            self._cleanup()

    def close(self) -> None:
        self.close_requested.set()
        self._thread.join()
        if self.cleanup_error is not None:
            raise self.cleanup_error


class _AutowareSession:
    """Evaluate readiness and engagement from nonblocking adapter events."""

    def __init__(self, system: AutowareDrivingSystem, context: ExternalDrivingContext,
                 town: str) -> None:
        self._system, self._context = system, context
        self._started = time.monotonic()
        self._phase = "startup"
        self._sim_time: float | None = None
        self._timeline: list[dict[str, Any]] = []
        self._pending: dict[int, str] = {}
        self._request_id = 0
        self._localization_attempts = 0
        self._retry_at = self._started
        self._adapter_connected: float | None = None
        self._missing_sensors = {topic.name for topic in system._readiness_topics}
        self._discovery: dict[str, Any] = {}
        self._pose: dict[str, Any] | None = None
        self._localization_error: dict[str, float] | None = None
        self._watch_started = self._started
        self._goal_accepted = False
        self._goal_attempts = 0
        self._goal_sent_at = self._started
        self._state: dict[str, Any] = {
            "mode": None, "autonomous_available": None, "in_transition": None,
            "route_state": None, "localization_state": None, "mrm_state": None, "mrm_behavior": None,
        }
        self._errors: list[str] = []
        self._uses_raw_mode = OPERATION_MODE_TOPIC in system.modified_topics
        self._engage_request: dict[str, Any] | None = None
        self._engage_ack: dict[str, Any] | None = None
        self._engage_confirmation: dict[str, Any] | None = None
        self._arrived: dict[str, Any] | None = None
        self._ticks_since_engage = 0
        self._stopped = False
        self._process_group = _AutowareProcessGroup(system, context, town)

    @property
    def interception_channel(self) -> MessageChannel | None:
        return self._process_group.interception_channel

    def _time(self) -> dict[str, Any]:
        return {"wall_time": datetime.now(timezone.utc).isoformat(),
                "wall_elapsed_s": time.monotonic() - self._started, "sim_time_s": self._sim_time}

    def _record(self, name: str, **detail: Any) -> None:
        self._timeline.append({"event": name, **self._time(), **detail})

    def _next(self, milestone: str, phase: str) -> None:
        self._record(milestone)
        self._phase = phase

    def _send(self, call: str, **args: Any) -> None:
        self._request_id += 1
        self._pending[self._request_id] = call
        self._process_group.commands.put({"id": self._request_id, "call": call, "args": args})

    def _fail(self, reason: str) -> None:
        self._errors.append(reason)

    def _result(self, event: dict[str, Any]) -> None:
        call = self._pending.pop(event["id"], None)
        if call is None:
            self._fail(f"Unexpected Autoware adapter response: {event}")
            return
        if call == "initialize":
            self._record("localization_response", attempt=self._localization_attempts,
                         success=event["success"], message=event.get("message", ""),
                         code=event.get("code"))
            if event["success"]:
                self._phase = "wait for localization INITIALIZED"
            elif self._localization_attempts == _LOCALIZATION_ATTEMPTS:
                self._fail(f"Localization rejected all {_LOCALIZATION_ATTEMPTS} requests: "
                           f"{event.get('message', '')}")
            else:
                self._retry_at = time.monotonic() + _LOCALIZATION_RETRY_S
        elif call == "goal":
            if event["success"]:
                self._goal_accepted = True
            else:
                self._fail(f"Goal rejected: {event.get('message', '')}")
        else:
            if event["success"]:
                self._engage_ack = self._time()
            else:
                self._fail(f"Autonomous mode request rejected: {event.get('message', '')}")

    def _drain(self) -> None:
        for _ in range(512):
            try:
                event = self._process_group.events.get_nowait()
            except Empty:
                return
            kind = event["event"]
            if kind == "failure":
                self._fail(event["message"])
            elif kind == "milestone":
                self._record(event["name"])
            elif kind == "connected":
                self._adapter_connected = time.monotonic()
                self._next("adapter_connected", "wait for ADAPI")
            elif kind == "discovery":
                self._discovery = event
            elif kind == "mode":
                self._state["autonomous_available"] = event["available"]
                if not self._uses_raw_mode or self._engage_request is None:
                    self._state.update(mode=event["mode"], in_transition=event["in_transition"])
            elif kind == "raw_mode":
                self._state["operation_mode_state"] = event["raw"]
                if self._uses_raw_mode and self._engage_request is not None:
                    self._state.update(mode=event["mode"], in_transition=event["in_transition"])
            elif kind == "localization":
                self._state["localization_state"] = event["state"]
            elif kind == "route":
                self._state["route_state"] = event["state"]
                if event["state"] == _ROUTE_ARRIVED and self._arrived is None:
                    self._arrived = self._time()
            elif kind == "mrm":
                self._state.update(mrm_state=event["state"], mrm_behavior=event["behavior"])
            elif kind == "pose":
                self._pose = event
            elif kind == "sensor_received":
                topic = event["topic"]
                if topic in self._missing_sensors:
                    self._missing_sensors.remove(topic)
                    self._record("sensor_received", topic=topic)
            elif kind == "distortion" and self._phase == "check pointcloud distortion":
                self._fail(f"Pointcloud distortion diagnostic {event['name']}: {event['message']}")
            elif kind == "result":
                self._result(event)

    def _raise_failure(self) -> None:
        if self._errors:
            logs = self._process_group.recent_logs or "No process output collected yet."
            raise RuntimeError(
                f"Autoware {self._phase}: {self._errors[0]}\nLast ADAPI state: "
                f"{json.dumps(self._state, sort_keys=True)}\nLast process logs:\n{logs}\n"
                f"Run logs: {self._process_group.directory}"
            )

    def _pose_gate(self, truth: np.ndarray) -> bool:
        pose = self._pose
        if pose is None:
            return False
        yaw = math.atan2(truth[1, 0], truth[0, 0])
        x = truth[0, 3] - _REAR_AXLE_OFFSET_M * math.cos(yaw)
        y = truth[1, 3] - _REAR_AXLE_OFFSET_M * math.sin(yaw)
        distance = math.hypot(pose["x"] - x, pose["y"] - y)
        angle = abs(math.degrees((pose["yaw_rad"] - yaw + math.pi) % math.tau - math.pi))
        self._localization_error = {"distance_m": distance, "yaw_error_deg": angle}
        return (distance <= self._system.localization_tolerance_m
                and angle <= self._system.localization_tolerance_deg)

    def _readiness(self, truth: np.ndarray, now: float) -> None:
        if self._phase == "wait for ADAPI":
            if self._discovery.get("autonomous"):
                self._next("adapi_ready", "initialize localization")
        elif self._phase == "initialize localization":
            if not self._pending and now >= self._retry_at and self._discovery.get("initialize"):
                self._localization_attempts += 1
                self._send("initialize")
                self._record("localization_request", attempt=self._localization_attempts)
        elif self._phase == "wait for localization INITIALIZED":
            if self._state["localization_state"] == _LOCALIZATION_INITIALIZED:
                self._next("localization_initialized", "validate localization")
        elif self._phase == "validate localization":
            if self._pose_gate(truth):
                self._record("localization_check_passed", **(self._localization_error or {}))
                self._watch_started = now
                self._phase = "check pointcloud distortion"
        elif self._phase == "check pointcloud distortion":
            if now >= self._watch_started + self._system.distortion_check_s:
                self._next("distortion_check_passed", "wait for goal subscriber")
        elif self._phase == "wait for goal subscriber":
            if self._discovery.get("goal_subscriber"):
                self._request_goal(now)
                self._phase = "wait for route SET"
        elif self._phase == "wait for route SET":
            if self._goal_accepted and self._state["route_state"] == _ROUTE_SET:
                self._next("route_set", "wait for autonomous availability")
            elif "goal" not in self._pending.values() and now >= self._goal_sent_at + _GOAL_RETRY_S:
                self._request_goal(now)
        elif self._phase == "wait for autonomous availability":
            if not self._missing_sensors and self._state["autonomous_available"]:
                self._next("autonomous_available", "ready")

    def _request_goal(self, now: float) -> None:
        self._goal_attempts += 1
        self._goal_sent_at = now
        self._send("goal", **self._context.ego_goal)
        self._record("goal_requested", attempt=self._goal_attempts)

    def poll(self, ego_pose: np.ndarray, sim_time: float) -> bool:
        self._sim_time = sim_time
        self._drain()
        relay_ready = self._check_relay()
        self._raise_failure()
        if self._phase == "ready" and relay_ready:
            return True
        now = time.monotonic()
        startup_expired = now >= self._started + self._system.startup_timeout_s
        missing = [topic for topic in self._system._readiness_topics
                   if topic.name in self._missing_sensors]
        direct = [(topic, topic.timeout_s) for topic in missing if topic.timeout_s is not None]
        connected = self._adapter_connected
        if connected is not None and direct and (startup_expired or any(
                now >= connected + timeout_s for _, timeout_s in direct)):
            self._fail_missing([topic for topic, _ in direct])
        elif startup_expired:
            if missing and self._phase == "wait for autonomous availability":
                self._fail_missing(missing)
            elif self._phase == "ready" and not relay_ready:
                self._fail("ROS interception graph did not become ready before startup timed out")
            elif self._phase == "wait for route SET":
                self._fail(f"Goal rejected: route did not become SET after {self._goal_attempts} "
                           "goal requests before startup timed out")
            else:
                detail = (f". Last localization error: {self._localization_error}"
                          if self._phase == "validate localization" else "")
                self._fail(f"Startup timed out after {self._system.startup_timeout_s:g} s{detail}")
        self._raise_failure()
        self._readiness(ego_pose, now)
        return self._phase == "ready" and relay_ready

    def _fail_missing(self, topics: Sequence[ReadinessTopic]) -> None:
        names = ", ".join(sorted(topic.name for topic in topics))
        hints = " ".join(dict.fromkeys(topic.hint for topic in topics))
        self._fail(f"Missing messages on required topics: {names}. {hints}")

    def _check_relay(self) -> bool:
        channel = self._process_group.interception_channel
        if channel is None:
            return True
        try:
            channel.check()
        except (OSError, RuntimeError) as error:
            self._fail(str(error))
        return channel.ready

    def engage(self) -> None:
        self._drain()
        relay_ready = self._check_relay()
        self._raise_failure()
        if self._phase != "ready" or not relay_ready:
            raise RuntimeError("Autoware must be ready before requesting autonomous mode")
        self._phase = "engage autonomous mode"
        self._engage_request = self._time()
        if self._uses_raw_mode:
            self._state.update(mode=None, in_transition=None)
        self._send("engage")

    def check(self) -> None:
        self._check_relay()
        if self._engage_request is None:
            self._drain()
            self._raise_failure()
            return
        self._ticks_since_engage += 1
        elapsed = self._ticks_since_engage / self._context.tick_hz
        origin = self._engage_request["sim_time_s"]
        assert origin is not None
        self._sim_time = origin + elapsed
        self._drain()
        self._raise_failure()
        if self._engage_confirmation is not None:
            return
        if (self._engage_ack is not None and self._state["mode"] == _MODE_AUTONOMOUS
                and not self._state["in_transition"]):
            self._engage_confirmation = self._time()
            self._phase = "autonomous run"
        elif elapsed >= self._system.engage_timeout_s:
            self._fail("Autoware did not enter AUTONOMOUS before the simulation-time deadline")
            self._raise_failure()

    def telemetry(self) -> dict[str, Any]:
        return dict(self._state)

    def report(self) -> dict[str, Any]:
        return {
            "container_name": self._process_group.name,
            "readiness": [dict(entry) for entry in self._timeline],
            "engage_request": self._engage_request and dict(self._engage_request),
            "engage_response": self._engage_ack and dict(self._engage_ack),
            "engage_confirmation": self._engage_confirmation and dict(self._engage_confirmation),
            "arrived": self._arrived and dict(self._arrived),
            "logs": {key: str(path) for key, path in self._process_group.logs.items()},
        }

    def stop(self) -> None:
        if not self._stopped:
            self._stopped = True
            self._process_group.close()


__all__ = ["AutowareDrivingSystem", "DEFAULT_AUTOWARE_IMAGE"]
