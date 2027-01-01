# Implement an attack

> **Audience:** Attack authors.
>
> **Outcome:** Prepare artifacts and deploy actions on selected segments through public interfaces.
>
> **Prerequisites:** [Architecture](../concepts/architecture.md).

## What a user implements

Every attack has an offline phase and an online phase. Either phase can be a no-op. Keep
reusable parameters on `Attack` and mutable per-run state on a fresh `AttackRuntime`.

| Entry point | Responsibility |
|---|---|
| `target_type` | Declare the segment target type required by the attack |
| `deployment_ticks(segment)` | Declare the deployment tick budget needed before the first capture |
| `run_offline(context)` | Prepare and return artifacts. The default returns `None` |
| `create_runtime(segment, artifacts, scenario_map)` | Create a fresh runtime for the online phase |

Use [Experiment workflows](experiments.md) for preparation, execution and resume semantics.
Constructor signatures, constraints and errors are in the
[Python API](../reference/python-api.md).

## Write your first attack

Put user implementations in your own package, placed as described in
[User packages](../getting-started/installation.md#user-packages). Reference them by a full type
path:

```yaml
attacks:
  speed_spoof:
    type: my_project.attacks:SpeedSpoofAttack
    options:
      reported_speed: 0.0
```

A supplied attack uses the
[implemented-attacks layout](../../avsectester/attacks/implemented/README.md). Keep explicit
constructor parameters as attributes with the same names, or override
`configuration_parameters()` to describe the configured inputs. Filesystem options follow
[Path resolution](../reference/configuration.md#constructor-filesystem-parameters).

This example defines an online phase that changes model-visible speed:

<!-- runnable -->
```python
from dataclasses import replace
from avsectester.attacks import Attack, AttackRuntime, AVStackAttackAction

class SpeedSpoofAttack(Attack):
    def __init__(self, reported_speed=0.0):
        self.reported_speed = reported_speed

    def create_runtime(self, segment, artifacts, scenario_map):
        return SpeedSpoofAttackRuntime(self.reported_speed)

class SpeedSpoofAttackRuntime(AttackRuntime):
    def __init__(self, reported_speed):
        self.reported_speed = reported_speed

    def step(self, context):
        return [AVStackAttackAction("observation", self.spoof)]

    def spoof(self, observation, context):
        context.record_output("reported_speed", self.reported_speed)
        return replace(observation, ego_speed=self.reported_speed)
```

The modified observation reaches the driving system while physical states remain unchanged. The
[Runtime reference](../reference/runtime.md) defines the recorded inputs, commands and
action receipts.

## Use segment targets

An experiment supplies a common set of [segments](segments.md) to every attack. Set `target_type`
if your attack needs a specific target such as `StopSignTarget`. The default `None` accepts any
target and windows with no target. A runtime receives the target on its `ScenarioSegment` and
can use the scene map passed to `create_runtime` to resolve referenced IDs.

## Offline phase

Build a candidate request from the `OfflineContext` and the selected segment. Here, `self` is
the attack and `artifacts` contains the candidate's prepared parameters.

```python
from avsectester.execution.services import CandidateRequest
from avsectester.execution.runner import RecordingPolicy

request = CandidateRequest(
    segment=segment, seed=context.seed, decision_steps=segment.decision_steps,
    environment=context.environment, recording=RecordingPolicy(),
    attack=self, artifacts=artifacts)
with context.services.session(context.seed) as session:
    log = session.rollout(request)
```

Set `terminate_when` to a predicate on each recorded `StepRecord` to finish a candidate early
while retaining its recorded steps and normal attack cleanup.

`session.first_decision(segment, frame, sensor_ids, environment=..., attack=..., artifacts=...)`
rolls out from `frame` to the segment's stop and ends after the first decision. It returns the
model-visible observation with the recorded camera history of `sensor_ids` and the driving
system's component log. White-box attacks use it to build scorer targets from that decision.

`context.services.dataset` is the experiment's dataset. Its
`scenario_map(segment.scenario_id)` returns a segment's semantic map for scoring candidates.

Use `context.segments` for training and `context.validation_segments` for validation. See
[Segments](segments.md) for assigning parts and configuring execution membership.

Use [Optimization tools](optimization.md) to sample inputs, score candidates and collect
offline reports.

The services available through the context provide sensor reads, rendering, component
evaluations, scores and candidate rollouts. This example reads detached geometry and separates
captured pixels from sensor-environment output using the shared in-memory components:

<!-- runnable -->
```python
import numpy as np
from avsectester.execution.services import ClosedLoopServices, SensorRequest
from tests.fakes import MemoryDataset, MemorySimulator

dataset = MemoryDataset()
environment = {"sensors": [{"type": "GaussianNoise", "camera": "front",
                             "options": {"severity": 0.2}}]}
with ClosedLoopServices(dataset, MemorySimulator()) as services:
    frames = dataset.frames("scene")
    with services.session(7) as session:
        samples = [session.read_sensors(SensorRequest(
            "scene", frame, ("front",), environment, views=True))
            for frame in frames[1:4]]
        plain = session.read_sensors(SensorRequest("scene", frames[3], ("front",)))

optimization_samples = [
    {"image": sample.views["front"].data, "camera": sample.views["front"].camera,
     "cam_from_world": sample.views["front"].cam_from_world,
     "actors": sample.views["front"].actors, "ego": sample.views["front"].ego}
    for sample in samples]
assert len(optimization_samples) == 3 and not plain.views
assert all(sample.views["front"].native == {} for sample in samples)
assert all(sample["cam_from_world"].shape == (4, 4) for sample in optimization_samples)
assert np.any(samples[0].observation.sensor_data["front"] != optimization_samples[0]["image"])
```

Use `session.render` to evaluate deployed world or sensor actions, and `session.render_batch` for
several images of one frame. Use `session.rollout` when
the objective depends on a driving response. Each candidate has its own run state. Service
request records and capability checks are defined in the
[Python API](../reference/python-api.md).

## Online phase

Subscribe to `ResultSubscription("observation")` to read the input observation in `step`.
Sensor-action timing and duration follow [Runtime](../reference/runtime.md#attack-actions).

The deployment tick budget is the maximum of
`hooks.setup_ticks + attack.deployment_ticks(segment)` across all configured attacks, segments,
seeds and treatments. Every treatment uses that budget. Larger budgets can make early starts
fail `can_start_at`. A runtime must satisfy
`runtime.setup_ticks <= attack.deployment_ticks(segment)`.

A runtime's `setup` returns world actions. `step` returns the actions for a decision. `stop`
releases its own resources. Declare snapshot reads with `ResultSubscription`. The context
supplies snapshots and a clock, rather than a service that advances the world.

Choose `WorldAttackAction` for physical-world changes, `SensorAttackAction` for sensor-data
replacement, and `AVStackAttackAction` for a driving-system stage value. The
[Runtime reference](../reference/runtime.md) describes their application order and stage semantics.
For insertion, `InsertObject` and `MoveObject` are world actions. `InsertionAttackAction` is a
`SensorAttackAction`. Object coordinates use +X forward, +Y left and +Z up.

Use `SetActorState` to set an existing actor's physical state. The supplied relocation
workflow is described in [Hosted Autoware](../examples/hosted-autoware.md).

Placement tools belong to `attack.insertion`, not the dataset. A `SensorView` supplies camera
geometry, actor poses and available depth for sensor composition. See
[Image insertion](../examples/image-insertion.md) and
[Physical patch](../examples/physical-patch.md) for the supplied deployment paths.

### Hosted Autoware messages

In a hosted CARLA experiment, add `/sensing/imu/tamagawa/imu_raw` and `/planning/trajectory` to
`simulator.options.external_driving_system.options.modified_topics` for these actions.
`SensorAttackAction.sensor` names the rig entry. `AVStackAttackAction.stage` names the original
output topic. Return the actions from `AttackRuntime.step`. Both receive and return `RosMessage`
objects.

Use `observed_topics` to subscribe passively. Read-only hooks receive observed messages, and
RunLog can save their payloads. Attack runtimes do not receive observed messages, and neither
`SensorAttackAction` nor `AVStackAttackAction` can target them. For duration rules see
[Message stages](../reference/runtime.md#ros-message-stages), and for recording message contents see
[Hosted Autoware](../examples/hosted-autoware.md).

User callbacks run serially with message-stage hooks and actions. Time spent in a callback can
delay messages waiting to be processed. See
[message-stage timing](../reference/runtime.md#ros-message-stages).

```python
from avsectester.attacks import AVStackAttackAction, SensorAttackAction
from avsectester.data_types import RosMessage


class IncreaseImuUncertainty(SensorAttackAction):
    sensor = "imu"

    def apply(self, data, view):
        covariance = data.fields["angular_velocity_covariance"]
        if covariance[0] < 0:
            return data
        return RosMessage(data.type, {**data.fields, "angular_velocity_covariance": 2 * covariance})


def stationary_trajectory(message, context):
    points = message.fields["points"].copy()
    points["longitudinal_velocity_mps"] = 0.0
    return RosMessage(message.type, {**message.fields, "points": points})


actions = [
    IncreaseImuUncertainty(),
    AVStackAttackAction("/planning/trajectory", stationary_trajectory),
]
```

## Insert a world object

Return `InsertObject` from setup to include an object in the first capture. The action registers
removal with the run's resources. Use `obstacle=False` for a drivable surface so
`DrivingMetrics` excludes it from geometric collision and distance checks. This example needs
no simulator server or model weights:

<!-- runnable -->
```python
import numpy as np
from avsectester.attacks import AttackRuntime
from avsectester.attacks.insertion import InsertObject
from avsectester.execution.runner import ClosedLoopRunner, RunRequest
from avsectester.rendering import ObjectAsset
from tests.fakes import ConstantAVStack, MemorySimulator

texture = np.full((96, 96, 4), (180, 20, 20, 255), dtype=np.uint8)
texture[12:-12, 12:-12, :3] = (240, 240, 240)
asset = ObjectAsset.from_panel(texture, category="stop_sign", width_m=0.9,
                               mount_height_m=1.5, post_count=1)
world_from_object = np.eye(4)
world_from_object[:3, :3] = np.diag([-1.0, -1.0, 1.0])
world_from_object[:3, 3] = (8.0, 0.0, 0.0)

class PlaceSignAttackRuntime(AttackRuntime):
    def setup(self, context):
        return [InsertObject("demo_stop_sign", asset, world_from_object)]

with MemorySimulator().create_runtime() as simulator_runtime:
    log = ClosedLoopRunner().run(simulator_runtime, ConstantAVStack(),
                                RunRequest(1, attacks=(PlaceSignAttackRuntime(),)))
    assert "demo_stop_sign" in log.steps[0].physical_pre.objects
    assert not simulator_runtime.state().objects
assert log.status == "completed"
```

Return `MoveObject` from `step` with the object's target pose at the next decision. See
[Moving inserted objects](../reference/runtime.md#moving-inserted-objects) for timing and history.

```python
from avsectester.attacks.insertion import MoveObject

def step(self, context):
    target = world_from_object.copy()
    target[0, 3] += 0.2 * (context.step + 1)
    return [MoveObject("demo_stop_sign", target)]
```

`ObjectAsset` uses a bottom-center local origin. Convert a map feature's reference point before
placing the asset. `InsertObject` also accepts a `MeshAsset` for NuRec scene insertion.

For an attack that changes a surface texture, provide the unmodified `nominal_texture` and
declare the texels the attack may change with `editable_mask`. If the mask is omitted, a
surface with a nominal texture is fully editable. A surface without a nominal texture is
fixed. [Image harmonization](simulators.md#image-harmonization) uses this declaration to
composite the editable texels after the frame harmonizer runs.

See [inserted world objects](simulators.md#inserted-world-objects) for supported insertion modes.
Geometry records and asset constraints are in the
[Python API](../reference/python-api.md). This example derives a sign placement from a
semantic map:

<!-- runnable -->
```python
import numpy as np
from avsectester.attacks import AttackRuntime
from avsectester.attacks.insertion import InsertObject
from avsectester.execution.runner import ClosedLoopRunner, RecordingPolicy, RunRequest
from avsectester.geometry.poses import transform
from avsectester.maps import Lane, ScenarioMap, StopLine, TrafficControl
from avsectester.rendering import ObjectAsset
from tests.fakes import ConstantAVStack, MemoryDataset, MemorySimulator

centerline = np.array([[0.0, 0.0, 0.0], [12.0, 0.0, 0.0]])
lane = Lane("approach", centerline, centerline + (0.0, 2.0, 0.0),
            centerline - (0.0, 2.0, 0.0))
face_pose = np.eye(4)
face_pose[:3, :3] = np.diag([-1.0, -1.0, 1.0])
face_pose[:3, 3] = (8.0, 0.0, 2.0)
control = TrafficControl("stop", "stop_sign", "demo_stop_sign", face_pose,
                         (0.02, 0.9, 0.9), pose_reference="face_center",
                         lane_ids=(lane.id,), stop_line_id="stop-line")
stop_line = StopLine("stop-line", np.array([[7.0, -2.0, 0.0], [7.0, 2.0, 0.0]]),
                     native_category="STOP", kind="stop_sign",
                     lane_ids=(lane.id,), control_id=control.id)
dataset = MemoryDataset(maps={"scene": ScenarioMap(
    lanes={lane.id: lane}, traffic_controls={control.id: control},
    stop_lines={stop_line.id: stop_line})})
scenario_map = dataset.scenario_map("scene")
control = scenario_map.traffic_controls["stop"]
assert control.pose_reference == "face_center"
center = control.pose[:3, 3]
candidates = []
for lane_id in control.lane_ids:  # the nearest centerline point over every governed lane
    centerline = scenario_map.lanes[lane_id].centerline
    starts, vectors = centerline[:-1], np.diff(centerline, axis=0)
    fraction = np.clip(np.sum((center - starts) * vectors, axis=1)
                       / np.sum(vectors * vectors, axis=1), 0.0, 1.0)
    candidates.append(starts + fraction[:, None] * vectors)
points = np.concatenate(candidates)
ground_z = points[np.argmin(np.linalg.norm(points - center, axis=1))][2]
c = control.pose[2, 3] - ground_z
width = control.extent[1]
texture = np.full((96, 96, 4), (180, 20, 20, 255), dtype=np.uint8)
texture[12:-12, 12:-12, :3] = (240, 240, 240)
# The face height follows the texture aspect ratio, which may differ from the mapped box.
face_height = width * texture.shape[0] / texture.shape[1]
asset = ObjectAsset.from_panel(texture, category="stop_sign", width_m=width,
                               mount_height_m=c - face_height / 2, post_count=1)
offset = np.eye(4)
offset[2, 3] = -c
world_from_object = control.pose @ offset
face_corners = transform(world_from_object, asset.surfaces[-1].corners)
post_corners = transform(world_from_object, asset.surfaces[0].corners)
np.testing.assert_allclose(face_corners.mean(axis=0), control.pose[:3, 3])
np.testing.assert_allclose(post_corners[:, 2].min(), ground_z)

class PlaceSignAttackRuntime(AttackRuntime):
    def setup(self, context):
        return [InsertObject("demo_stop_sign", asset, world_from_object)]

with MemorySimulator().create_runtime() as simulator_runtime:
    start = dataset.scenario_start("scene", dataset.frames("scene")[0])
    simulator_runtime.reset(start)
    clean = simulator_runtime.observe().sensor_data["front"].copy()
    log = ClosedLoopRunner().run(simulator_runtime, ConstantAVStack(),
        RunRequest(1, start=start, attacks=(PlaceSignAttackRuntime(),),
                   recording=RecordingPolicy(sensor_ids=("front",), representations=("raw",))))
    record = log.steps[0]
    np.testing.assert_allclose(record.physical_pre.objects["demo_stop_sign"].pose,
                               world_from_object)
    assert np.any(record.raw_observation.sensor_data["front"] != clean)
    assert record.object_visibility["demo_stop_sign"]["front"].visible_pixels > 0
    assert not simulator_runtime.state().objects
assert log.status == "completed"
```

World insertion, visibility, depth, occlusion and non-camera limitations are defined by the
[Simulator guide](simulators.md). Pass a harmonizer through the placed object or insertion
action. [Optimization tools](optimization.md) explains the differentiable composition path.

An inserted object changes the scene even without an adversarial pattern. Compare an attack that
inserts an object with a treatment that inserts the same object with its unmodified texture, as
the stop-sign example's `clean` treatment does. An unattacked treatment measures the object's own
effect.

## Persist artifacts

Return artifacts explicitly from `run_offline`. Pass them to each runtime. Override
`save_artifacts` and `load_artifacts` together when a custom storage format is needed.
Returning `None` creates no artifact files, and the runtime receives `None` after loading.
Persistence must not change the attack's configured inputs. See the
[Attack API](../reference/python-api.md#avsectesterattacksattack) for the storage contract.

## Next steps

Read [Optimization tools](optimization.md), [Examples](../examples/README.md)
and [Evaluation](evaluation.md).
