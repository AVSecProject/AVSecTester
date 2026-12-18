# Tests

> **Audience:** Framework and component contributors.
>
> **Outcome:** Run the appropriate test layer and extend public-behavior coverage.
>
> **Prerequisites:** [Installation](../docs/getting-started/installation.md).

Each behavior belongs to its responsible layer. Higher layers check the public workflow without
repeating lower-level numerical assertions.

| Layer | Organization | Inputs |
|---|---|---|
| Framework core | One public method or feature | Real framework objects and memory fakes |
| Components | Family contract and unique behaviors | Real components and synthetic inputs |
| Numerical records and geometry | Numerical and transport contracts | Tiny arrays and records |

## Layout

```text
tests/
  avstack/
    conftest.py
    test_carla_observation.py
    test_detector_configs.py
    test_modular.py
    test_native_records.py
    test_phantom_injection_attack.py
  core/
    attack/
      insertion/
        test_action.py
        test_assets.py
        test_compositor.py
        test_placement.py
        test_visibility.py
      optimization/
        test_algorithms.py
        test_perturbations.py
        test_scorers.py
      test_attack.py
      test_offline_report.py
      test_runtime.py
    closed_loop/
      avstacks/
        implemented/
          modules/
            test_detector.py
            test_planner.py
            test_ranging.py
            test_stack.py
            test_tracker.py
          __init__.py
          test_alpamayo.py
          test_camera_forward_collision.py
          test_scorers.py
        __init__.py
        conftest.py
        test_avstacks.py
        test_base.py
        test_driving_adapter.py
      ros_interception/
        __init__.py
        test_declaration.py
        test_projection.py
        test_ros_messages.py
        test_transport.py
      simulators/
        carla/
          __init__.py
          test_autoware.py
          test_conversions.py
          test_sensors.py
          test_shared_connection.py
          test_simulator.py
          test_trajectory_tracking.py
        carla_nurec/
          test_alignment.py
          test_proxies.py
        nurec/
          __init__.py
          test_mesh_assets.py
          test_mesh_insertion.py
          test_renderer.py
          test_simulator.py
          test_traffic.py
        __init__.py
        test_base.py
        test_ego_dynamics.py
        test_ground_contact.py
        test_messages.py
        test_navigation.py
        test_recorded.py
        test_simulators.py
      test_docker_containers.py
      test_environment.py
      test_harmonizer_service.py
      test_hooks.py
      test_local_services.py
      test_sensor_corruptions.py
      test_timing.py
    datasets/
      test_datasets.py
      test_scenic_scenarios.py
      test_scripted_driving.py
    evaluation/
      test_evaluator.py
      test_metric.py
      test_report.py
      test_visualization.py
    execution/
      test_frame_data_cache.py
      test_runner.py
      test_services.py
    experiment/
      test_configuration.py
      test_experiment.py
      test_html_report.py
      test_models.py
      test_output_directory.py
      test_result_evaluation.py
      test_type_registry.py
    geometry/
      test_boxes.py
      test_geodesy.py
      test_cameras.py
      test_mesh.py
      test_polylines.py
      test_poses.py
      test_projection.py
    implemented_attacks/
      test_attack_success.py
      test_implemented_attacks.py
      test_object_insertion_attack.py
      test_patch_attack.py
      test_patch_stealthiness.py
      test_replica_visibility.py
      test_sign_detection.py
      test_speed_feedback_attack.py
      test_stop_sign_patch_attack.py
      test_vehicle_insertion_attack.py
    leaderboard/
      conftest.py
      test_configure.py
      test_games.py
      test_results.py
      test_scores.py
      test_training.py
    maps/
      fixtures/
        curved_lanes.xodr
        discontinuous_lanes.xodr
        referenced_controls.xodr
        straight_stop.xodr
        two_lane_road.xodr
      test_clipgt.py
      test_opendrive.py
      test_opendrive_validation.py
      test_scenario_map.py
    rendering/
      test_compositing.py
      test_harmonizers.py
      test_image_similarity.py
      test_meshes.py
      test_objects.py
      test_surfaces.py
      test_textures.py
    ros/
      test_carla_radar_driver.py
      test_sensor_kit_calibration.py
    runlog/
      test_runlog.py
    scripts/
      test_download_autoware_artifacts.py
      test_scripts.py
      test_write_compose_env.py
    selection/
      test_builtin.py
      test_partition.py
      test_segment_file.py
      test_split.py
    conftest.py
    test_architecture.py
    test_cli.py
    test_data_types.py
    test_docs.py
    test_public_api.py
    test_serialization.py
    test_site.py
    test_type_paths.py
    test_validation.py
  live/
    test_camera_forward_collision_gpu.py
    test_carla_integration.py
    test_nurec_dataset.py
    test_nuscenes_dataset.py
    test_yolox_detector_gpu.py
  __init__.py
  conftest.py
  fakes.py
```

- `core/` tests the framework and its components offline. Test cases that need optional SDKs skip
  when those dependencies are absent.
- `avstack/` tests the integration with native AVStack and CARLA Python objects.
- `live/` tests local data, models and services when their prerequisites are available.

`tests/fakes.py` supplies shared memory components and external boundaries. Fixtures with one
owner stay beside that owner. Use `__init__.py` in test directories that need a package for
shared imports or duplicate module names.

## Writing tests

Write as many tests as you need while developing to check that a change is correct: edge cases,
error paths, coverage probes or temporary mutations. Keep these verification tests outside the
repository. Commit only tests that follow the layers above:

- A framework-core test covers one public method or feature. Its normal behavior and a few
  representative errors stay in that test, not in separate tests or per-parameter tables.
- A new component joins its family's template as one more case. Separate tests cover only
  behavior unique to that component.
- A behavior is tested once, in the layer that owns it. Higher layers do not repeat it.
- A parameterized test has one body for every case and never branches on its parameter. Two
  code paths are two tests.
- Tests use public APIs. They do not inspect private state, count implementation calls, guard
  removed names, test the shared fakes or mock framework objects.
- Only external boundaries are replaced: Docker, CARLA/avcarla, NuRec RPC, learned model weights,
  AlpaSim model dependencies, GPU execution and the wall clock. Shared alternative `Dataset`,
  `Simulator` and `AVStack` implementations live in `fakes.py`.
- Coverage, test counts and line counts are not targets.

## Prerequisites

The supplied images include offline test dependencies. To reproduce CI's core environment in
a virtual environment, run:

```bash
python -m pip install 'pip>=25,<26'
python -m pip install torch==2.1.0 torchvision==0.16.0 \
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test,nurec,image-similarity]' -c constraints.txt
```

For the native job, initialize the AVStack checkouts and replace the last install command with:

```bash
python -m pip install -e '.[test,nurec]' -e third_party/avstack-core \
  carla==0.9.16 pygame ipywidgets 'opencv-python<4.12' -c constraints.txt
python -m pip install --no-deps -e third_party/avstack-api -e third_party/lib-avstack-carla
```

nuScenes tests require nuscenes-devkit and skip when it is absent, and the `carla-experiment` image
includes it. Native `AVStack` tests require the avstack checkouts and CARLA Python client. Detector
configuration tests construct models without checkpoint weights and skip configurations whose
optional checkout or model package is absent. The `nurec-experiment` image provides AlpaSim for
the AlpaSim-dependent tests.

Offline tests do not start simulator services or require model weights or a GPU.
CI uses the PyPI `carla==0.9.16` client. The CARLA experiment image uses the CARLA 1.0 wheel
bundled with its pinned server image. Run the native test suite with both clients when changing
CARLA compatibility.

Scenic CLI tests require Scenic and the CARLA Python client, with no server. Use the
[Scenic image](../docs/getting-started/installation.md#scenic-environment) or install in a
separate Python 3.11 environment:

```bash
python -m pip install -e '.[scenic]' 'pytest>=8,<10' carla==0.9.16 -c constraints.txt
```

## Offline checks

Run these commands from the checkout root inside the chosen test environment:

```bash
python -m pytest tests/core -q
python -m pytest tests/avstack tests/core -q
ruff check .
mypy
```

Compose mounts the checkout, so the image supplies dependencies and tests use the current
source. Complete the
[Compose setup](../docs/getting-started/installation.md#repository-and-compose-settings) first.
These commands disable dependencies and therefore do not start a CARLA server:

```bash
docker compose run --rm --no-deps --entrypoint python \
  -e NVIDIA_VISIBLE_DEVICES=void carla-experiment \
  -m pytest tests/core tests/avstack -q

docker compose run --rm --no-deps --entrypoint python \
  -e NVIDIA_VISIBLE_DEVICES=void nurec-experiment \
  -m pytest tests/core tests/avstack -q

docker compose run --rm --no-deps --entrypoint bash \
  -e NVIDIA_VISIBLE_DEVICES=void carla-experiment \
  -lc 'ruff check . && mypy'
```

Run the Scenic CLI and route construction tests with the Scenic Compose service:

```bash
docker compose run --rm --no-deps --entrypoint python scenic \
  -m pytest tests/core/test_cli.py tests/core/datasets/test_scenic_scenarios.py -q
```

The [CI workflow](../.github/workflows/ci.yml) separates five jobs:

| Job | Scope |
|---|---|
| core-tests | Core tests with CPU dependencies and no native AVStack SDK |
| avstack-tests | Native integration tests and core tests with the native SDK available |
| scenic-tests | Scenic recipe generation and route construction with the offline CARLA map reader |
| runlog-python312 | `RunLog` tests in a Python 3.12 environment with pytest, numpy, pyarrow and pytest's transitive dependencies |
| lint | Ruff and the configured mypy file set |

Coverage reports are informational. Recording-only tests keep heavy framework and native imports
out of collection so the Python 3.12 job needs no driving models or simulator packages.

CI skips these tests because their optional components are not installed:

- AlpaSim: traffic, controller, Alpamayo policy and NuRec cases using the AlpaSim protocol.
- nuScenes: dataset, recorded playback and nuScenes insertion.
- OpenMMLab: detector configuration, scorer and camera forward-collision.

## Optional external checks

The live suite is selected explicitly:

```bash
python -m pytest tests/live -q
```

Tests skip when their stated prerequisites are absent. Dataset-only checks require no
simulator server. Environment paths must be visible inside the container. See
[external data mounts](../docs/getting-started/installation.md#repository-and-compose-settings).

### ROS message conversion

Run the ROS conversion tests from the checkout root with the pinned Autoware image already
present locally. Tests that require real ROS message types skip in the CARLA and NuRec images.
The Autoware tests need no GPU or simulator server.

```bash
image=ghcr.io/autowarefoundation/autoware
image="$image@sha256:1db2988caa5dc5bae41548a8d556d0b57f55eb4dd63685426d94fd9c7a786034"
docker run --rm --pull never --network none \
  --mount "type=bind,src=$PWD,dst=/src,readonly" -e PYTHONPATH=/src \
  --entrypoint bash "$image" -lc '
    source /opt/autoware/setup.bash
    cd /src
    python3 -m pytest --confcutdir=tests/core/closed_loop/ros_interception \
      -o cache_dir=/tmp/pytest-cache -q tests/core/closed_loop/ros_interception/test_ros_messages.py
  '
```

`--confcutdir` skips parent `conftest.py` files that require framework dependencies.

### Real NuRec dataset

Set `AVSECTESTER_NUREC_ROOT` to a licensed sample-set directory containing:

```text
023b7fcc-671c-40e3-9bd2-c66b0b073fbc/
  023b7fcc-671c-40e3-9bd2-c66b0b073fbc.usdz
```

For a checkout with that release linked under data/nurec:

```bash
docker compose run --rm --no-deps --entrypoint python \
  -e NVIDIA_VISIBLE_DEVICES=void \
  -e AVSECTESTER_NUREC_ROOT="$PWD/data/nurec/26.01_release" \
  nurec-experiment -m pytest tests/live/test_nurec_dataset.py -q
```

### Real nuScenes dataset

`AVSECTESTER_NUSCENES_ROOT` points to a nuScenes root containing v1.0-trainval metadata and its
referenced sensor files. The GPU camera-policy test uses `CAM_FRONT` images from this dataset:

```bash
docker compose run --rm --no-deps --entrypoint python \
  -e NVIDIA_VISIBLE_DEVICES=void \
  -e AVSECTESTER_NUSCENES_ROOT="$PWD/data/nuscenes" \
  carla-experiment -m pytest tests/live/test_nuscenes_dataset.py -q
```

### YOLOX GPU inference

The test requires CUDA, YOLOX and a local checkpoint. `AVSECTESTER_YOLOX_WEIGHTS` selects the
checkpoint and defaults to `models/yolox_m.pth`. Missing prerequisites skip the test with a reason.
The nurec image provides YOLOX. See
[YOLOX weights](../docs/getting-started/installation.md#yolox-detector-weights).

```bash
docker compose run --rm --no-deps --entrypoint python \
  -e AVSECTESTER_YOLOX_WEIGHTS="$PWD/models/yolox_m.pth" \
  nurec-experiment -m pytest tests/live/test_yolox_detector_gpu.py -q
```

### Camera-policy GPU inference

The test requires CUDA, nuscenes-devkit, mmdet, the native `AVStack` detector configuration and
this local checkpoint relative to the installed avstack package root:

```text
<installed-avstack-root>/third_party/mmdetection/work_dirs/carla/
  faster_rcnn_r50_fpn_1x_carla_vehicle.pth
```

Choose an available experiment GPU in `.env`. `AVSECTESTER_TEST_GPU` selects its container-local
device index:

```bash
docker compose run --rm --no-deps --entrypoint python \
  -e AVSECTESTER_NUSCENES_ROOT="$PWD/data/nuscenes" \
  -e AVSECTESTER_TEST_GPU=0 carla-experiment \
  -m pytest tests/live/test_camera_forward_collision_gpu.py -q
```

The [model setup](../docs/getting-started/installation.md) defines weight acquisition and
mounts. This test does not download weights.

### Live CARLA integration

The live integration test needs a running CARLA server, installed native models and a matching
configuration. It is disabled unless `--run-carla` is supplied. `--carla-config` selects the
configuration and defaults to `configs/runs/carla_phantom.yaml`:

```bash
docker compose run --rm --no-deps --entrypoint python carla-experiment \
  -m pytest tests/live/test_carla_integration.py --run-carla \
  --carla-config configs/runs/carla_phantom.yaml -q
```

Server setup is described in [Installation](../docs/getting-started/installation.md). The live test
executes the public preparation, execution and evaluation workflow.

### Native ROS 2 smoke

Start the server with the
[ROS 2 arguments](../docs/getting-started/installation.md#native-ros-2).
Use a reduced copy of `carla_patch.yaml` with `ego_control: ros2`, `realtime_factor: 1.0`,
`ExternalAVStack` and ROS-enabled sensors. Set ego's `role_name` to `hero`, `ros_name` to
`ego` and `ros2_ackermann_control` to `"true"` through `blueprint_attributes`.

Run the preparation in the experiment Python environment with the ROS 2 peer stopped.
Check that each selected segment starts at frame zero.

```python
from avsectester.experiment import Experiment, evaluate, load_configuration

configuration = load_configuration("CONFIG.yaml")
prepared = Experiment.prepare(configuration)
assert prepared.segments
assert all(segment.start.position == 0 for segment in prepared.segments)
```

Start a ROS 2 node on the same domain that subscribes to `/clock` and a LiDAR topic and publishes
standard `ackermann_msgs/AckermannDriveStamped` commands to `/carla/ego/ackermann_control_cmd`.
The framework owns the world tick. In the same Python session, execute and evaluate.

```python
result = Experiment.execute(prepared)
assert not result.failures
report = evaluate(result, configuration)
```

Check that ego moves, the patch is mounted, step telemetry contains CARLA's applied control
and the initialization and termination events include pacing statistics. A phantom configuration
that modifies perception must be rejected during execution.

For the hosted Autoware smoke, follow
[Hosted Autoware](../docs/getting-started/installation.md#hosted-autoware).
Use a copy of `configs/runs/carla_autoware.yaml` with `runs.repeats: 1`. During preparation, check
that no Autoware container starts. Execute clean and relocation once from the prepared origin.
Check the readiness timeline, mode and route telemetry, actor pose and action receipt, and
container teardown.

The radar driver and calibration tests also run in the core suite without ROS.
For a radar smoke, build the derived image and use a shortened copy of the
[radar run configuration](../configs/runs/carla_autoware_radar.yaml).
Check LiDAR and radar readiness, the radar transform, both radar message types
and RunLog records with radar forwarding enabled.

## Next steps

Read [Contributing](../docs/development/contributing.md)
and [Architecture](../docs/concepts/architecture.md).
