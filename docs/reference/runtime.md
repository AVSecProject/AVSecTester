# Runtime reference

> **Audience:** Adapter and attack implementers.
>
> **Outcome:** Look up decision order, stages, contexts and recorded evidence.
>
> **Prerequisites:** [Architecture](../concepts/architecture.md).

## Initialization

The caller creates `SimulatorRuntime` and `AVStack`. The runner validates hook stages,
environments and command compatibility before reset. The simulator prepares the selected origin
using the shared deployment tick budget, applies setup actions and captures the initial
observation. Simulator-specific origin and capture behavior is described
in [Simulators](../guides/simulators.md).

`AttackRuntime.setup` receives its subscribed state and returns zero or more `WorldAttackAction`
values. Actions register cleanup on the supplied `ExitStack`. See budget rules in
[Implement an attack](../guides/attacks.md#online-phase).

Driving-history acquisition follows
[Past observations](../guides/simulators.md#recorded-past-observations). The initialization
event includes the history count `past_captures` and `past_observations` with their `t` and
`vehicle_state`.

## One decision

Simulation events use integer timestamps and priorities. At the same timestamp, frames precede
localization, decisions and propagation. Computation finishes before virtual time advances.
Scheduling and duration calculations use integer microseconds. NuRec and in-memory `t` values
derive from that clock. CARLA preserves its native floating timestamps and recorded replay
preserves dataset timestamps. [Scheduling](configuration.md#scheduling) owns parameter names and
defaults.

Each sensor has an independent `frame_interval_us` clock. Frames end at the origin plus integer
multiples of that interval. A frame event occurs at its end and applies sensor actions, sensor
environments and `sensors.post`. Localization runs at decision timestamps and
`pose_reporting_interval_us` timestamps, using any frames that end exactly there. A pose
timestamp may have no frames. Frame state estimates interpolate between estimated poses.

At a decision timestamp:

1. Acquire frames ending exactly at that timestamp. The raw batch may be empty.
2. Call `AttackRuntime.step`, apply same-frame actions and process the frame batch.
3. Localize the decision pose after `sensors.post`.
4. Transfer all newly ended frames and pose estimates, then apply `observation` hooks.
5. Reset the stack on its first input, then request a command unless driving is skipped.
6. Apply command hooks and add the controller reference to the `planner_delay_us` buffer.
7. Select the buffered reference and propagate one control interval.

Intermediate pose events run localization without driving inference. Sensor clocks do not
determine the controller's integration or intermediate reporting times.

```mermaid
flowchart LR
    F[Frame clocks] --> S[Sensor actions and sensors.post]
    P[Pose reports] --> L[Localization]
    S --> B[New frames]
    L --> B
    B --> D[Decision input hooks and AV stack]
    D --> Q[planner_delay_us buffer]
    Q --> C[Controller and force_gt]
    C --> F
    C --> P
```

Feedback (`after_step` and `step.end`) uses the next decision timestamp's raw batch, containing
only frames ending exactly then. It may contain no sensor payloads. The terminal boundary has
physical state and any due raw frames but performs no further attack step, localization or
driving inference.

`RunRequest.terminate_when` receives the completed decision before the runner writes it.
The predicate runs under the decision handoff lock and returns true to end the run at that
boundary. The runner stores a separate snapshot of the record with any `not_applied` message
receipts added when the interval closes. If feedback, termination or planning the next
decision raises during handoff, the completed decision is saved before the run fails.

`SimulatorRuntime.configure_timing` sets clocks before reset. `advance_interval` propagates one
control interval and reports poses on `pose_reporting_interval_us`. `capture_at` reads scheduled
sensor frames using their interpolated physical start/end poses. It never adds integration
steps. Read physical truth with `state()` after publishing a timestamp with `capture_at`.
Read captured viewpoints with `sensor_view(sensor)`.

World actions returned by a decision apply at `simulator.step.pre`, before interval propagation.
Their effects appear in later frames. `InsertObject` has zero setup ticks. Setup insertions are
present in the first capture. Framework objects remain separate in `WorldSnapshot.objects`.

## Moving inserted objects

`MoveObject` and `SimulatorRuntime.move_object` set the inserted object's pose at the end of
the interval beginning at `simulator.step.pre`. Within the interval, translation is linear and
rotation uses spherical interpolation. In an interval without a move, the object stays in place.

At a movement endpoint, the recorded velocity is the velocity of the segment that arrived
there. Within a segment, velocity is its displacement divided by its duration. After the last
node, it is zero. At insertion and earlier, the velocity is the world-frame vector supplied to
`InsertObject` or `insert_object`, which defaults to zero.

An object inserted during reset is anchored to the origin capture. Earlier frames use its
insertion orientation and its position extrapolated backward from the origin with the initial
velocity. Objects inserted during a run are absent from the recorded history preceding it.

Offline rendering has no decision interval. Supply the object's pose for each requested frame
with `InsertObject`.

## Delivery and coordinates

`Observation.t`, `vehicle_state`, `ego_speed` and `route` describe the decision timestamp.
`deliveries[sensor_id]` contains this decision's newly ended frames, oldest first. Each
`DeliveredAcquisition` records its frame interval, native frame, payload, calibration, capture ID
and interpolated state estimate. `sensor_data` and `calibration` own the latest frame actually
delivered in this decision. A dropped frame affects only itself. A sensor is absent if no frame
for it was delivered. When every due frame of a sensor was dropped, `deliveries[sensor_id]` is
an empty tuple, so driving systems can tell a dropped sensor from one with no frame due.

`state_estimates` contains new localization results through the decision timestamp, oldest
first. Read frames through `delivered(sensor_id)` and poses through `estimated_states()`.
The latest frame reads the current payload and calibration mappings. A frame at the decision's
pose timestamp reads the current `vehicle_state` and `ego_speed`.
Earlier estimates stay unchanged. Stripped payloads read as `None`. See the
[observation API](python-api.md#avsectesterdata_types) for reading rules and errors.

Convert measurements with their frame's pose, not the decision pose. Observation hooks may
replace owner fields before inference. At a pose timestamp that also ends frames,
`localization.pre` edits to payloads and calibration update those frames before delivery.
Removing a model-input sensor raises an error when model-input recording selects its acquisition.
Raw-only recording can retain a sensor removed from model input.

`AVStack.reset(observation)` receives the first decision input. See
[Recorded input history](../guides/driving-systems.md#recorded-input-history) for the complete
`HistoryRequirement` contract. There is no separate history argument.

## Planner delay and recorded motion

`planner_delay_us` uses AlpaSim's delay-buffer selection. Add each reference with its decision
timestamp. Remove the oldest reference while a second reference is old enough for the delay,
then return the oldest remaining reference. A sole reference is returned immediately, even
before it has aged by the delay. Delay does not introduce a recorded-motion startup period.
`executed_command_issue_time_us` identifies the selected reference's generation time.

`Control.trajectory` is a sequence of waypoints `((x, y, z), (w, qx, qy, qz), t_us)`. Positions
in meters and orientation quaternions use the ego rig frame at the first waypoint's time, with
x forward, y left and z up. `t_us` is an integer timestamp in microseconds on the run clock, which
is `Observation.t` times one million. Timestamps strictly increase. Start a trajectory at the
observation time, as the supplied driving systems do with the identity pose. The controller
resolves the frame against its ego trajectory, so a delayed command keeps its generation-time
frame. Actuator commands have no spatial frame. `planned_min_speed` returns the slowest
horizontal speed between adjacent waypoints.

With an explicitly empty `command_modes` on the simulator and driving system, the driving system
returns `None`. This bypasses the delay buffer and records both produced and executed commands as
`None`. CARLA native ROS 2 control records the server's applied control in `telemetry.ego_control`.
Hosted Autoware records the latest mode, route, localization and MRM state in
`telemetry.external_driving_system`. Initialization records the readiness timeline. Termination
records engagement and arrival times and paths to the session logs. Metrics requiring executed
commands, including `brake_steps`, are unavailable. See
[native ROS 2 control](../guides/simulators.md#native-ros-2-control).

`force_gt_duration_us` configures recorded motion independently of planning delay. A decision
is `force_gt` when its target timestamp belongs to the inclusive interval from the origin
through the origin plus that duration. The target timestamp is the end of the control interval.

Trajectory simulators enqueue a recorded reference and track it during `force_gt`.
`StepRecord.executed_command` records that reference. Actuator simulators enqueue the driving
system's command but replay recorded world motion, so their `executed_command` is `None`. Skipping
inference produces empty `StepRecord.components` and `not_applied` receipts for actions whose stages
did not run.

See [NuRec recorded motion](../guides/simulators.md#recorded-motion) for reference trajectories and
physics blending, [scheduling constraints](configuration.md#scheduling) for inference skipping,
[recorded input ingestion](../guides/driving-systems.md#recorded-input-history) for skipped
inference, and [evaluation](../guides/evaluation.md#built-in-metrics) for decision exclusions.

## CARLA tick pacing

In a CARLA closed-loop run with `realtime_factor` set, each decision's `telemetry.pacing` lists the
ticks in its completed interval in execution order. CARLA follows the official Autoware demo's
cumulative schedule. Before a tick, it waits until the scheduled start. After the tick, it advances
the schedule by one pacing interval and checks how far the run has fallen behind. Lags up to 50 ms
can be recovered on subsequent ticks. A lag above 50 ms resets the scheduled start to the current
time.

At the origin, paced runs move the process's tracked Python objects into the permanent garbage
collection generation. Closing the runtime unfreezes the whole permanent generation, including
objects frozen before the run.

- `sleep_s` is the time spent waiting for the scheduled start.
- `command_s` is the time spent sending the queued native commands.
- `world_tick_s` is the duration of the CARLA world's tick call.
- `framework_s` is the time from the previous world tick's return to the next pacing check.
  It includes inter-tick capture, driving and recording work.
- `behind_schedule_s` is the positive lag after the tick and before any resynchronization.
  It is zero when the tick finishes on or ahead of schedule.
- `resynchronized` is true when this tick resets the schedule.
- `gc_s` is the time spent in Python garbage collection between successive world tick returns.
  The first sample counts collections from the start of pacing.
- `full_collections` counts generation 2 collections completed in that interval.

The initialization event's `initialization_report.realtime` and the termination event's `realtime`
contain statistics from the first paced hold tick. They report `ticks`, `behind_ticks`,
`resynchronizations`, `max_behind_schedule_s`, `elapsed_wall_s` and `actual_realtime_factor`. A tick
counts toward `behind_ticks` when its `behind_schedule_s` is positive. The initialization statistics
cover setup through the origin. The termination statistics include setup and execution, and
`realtime.post_origin` covers execution from the origin tick's return. Each group reports
`world_tick_s`, `framework_s`, `command_s` and `gc_s` with `mean`, `p95` and `max` in seconds. These
values are null when the group has no samples. `full_collections` is the sum for the group. The
initialization event records `gc_preexisting_frozen_objects` immediately before the freeze and
`gc_frozen_objects` immediately after it.

## Control visibility

At a decision boundary, feedback for the preceding interval finishes before `control` is
cleared. Input processing then sees `control=None`. Raw boundary rendering belongs to the
preceding interval and sees its executed reference. After buffer selection, simulator step
hooks, intermediate hooks and feedback see the actual controller reference. A zero-decision
run processes the origin through sensor environments, capture, localization and observation
hooks without attack `step` or sensor actions.

## Attack actions

| Action | Boundary |
|---|---|
| `WorldAttackAction` | Simulated-world changes |
| `SensorAttackAction` | Sensor capture changes, including camera, LiDAR, GNSS and IMU |
| `AVStackAttackAction` | Driving-system values from `localization.pre` through `command` |

Sensor actions, including overlapping durations, chain in issue order on independent data.
They preserve the raw capture and native calibration and acquisition metadata. Camera buffers
use RGB uint8.
`SensorAttackAction.active_for_us=0` applies once to the issuing decision's capture.
If its sensor has no frame ending then, the action receives `not_applied` with reason
`sensor_not_acquired_at_issue_time`. It does not modify a cached frame or a later acquisition.
A positive duration applies at every due capture in `[issue_time, issue_time + duration)`.
`None` lasts until the run ends.
Each application has its own receipt. An action that expires or stops without encountering a due
frame receives `not_applied` with reason `no_frame_during_active_interval`. A queued world
action whose application point was never reached receives
`run_ended_before_point_of_action`. When recorded motion skips inference, unexecuted
driving-system stages report `driving_system_skipped_during_force_gt`.
No attack step is called at intermediate captures.
`AVStackAttackAction` rejects `sensors.post`, which remains a normal hook stage. A requested
`AVStack` stage not reached in that decision makes the decision fail. When some sensor had no
frame due in that decision, the action instead receives `not_applied` with reason
`stage_not_executed`.
Action stages are checked when actions are issued. Hook stages and command modes are checked
when each run starts.

This action darkens a camera image until the run ends. Return it once from `AttackRuntime.step`:

<!-- runnable -->
```python
from dataclasses import dataclass

import numpy as np
from avsectester.attacks.runtime import SensorAttackAction


@dataclass(frozen=True)
class DarkenCamera(SensorAttackAction):
    factor: float
    sensor: str = "camera_front_wide_120fov"
    active_for_us: int | None = None

    def apply(self, data, view):
        return np.clip(np.rint(data * self.factor), 0, 255).astype(np.uint8)


image = np.full((4, 6, 3), 200, dtype=np.uint8)
assert DarkenCamera(factor=0.5).apply(image, None)[0, 0, 0] == 100
```

## Sensor views

`SensorView.camera` and `cam_from_world` describe optical geometry when available. Optical axes
are x right, y down, z forward. `sensor_from_world` describes the sensor body axes: x forward, y
left, z up. It is `None` when the sensor pose is unavailable. The two transforms are distinct for
cameras. `SimulatorRuntime.sensors` lists all views. `camera_sensors` lists its camera subset.
`SensorView.objects` contains the inserted objects associated with the capture.

`object_masks` maps those same object IDs to boolean H×W masks of visible pixels in `data`.
Each mask's pixel count equals the corresponding `ObjectVisibility.visible_pixels`.
`composition` describes how the framework composed objects into `data`.
`composition.plan.apply(composition.background).image` reproduces it. The record is
available for composite insertion and for scene insertion with a visible editable overlay.
Other captures have `composition=None`. `object_occlusion` is `geometry`, `rendered_probes` or
`scene_render`. Scene insertion uses `occlusion_tolerance_m=0.0`. See
[Simulators](../guides/simulators.md#inserted-world-objects) for insertion and visibility behavior.

## LiDAR data

`PointCloud` stores a scan in the sensor coordinate frame at scan end. Its axes are x forward,
y left and z up, with distances in meters. `Observation.sensor_data` stores the cloud and
`Observation.calibration` stores its `LidarCalibration` under the same sensor name.

| Record | Field | Meaning |
|---|---|---|
| `PointCloud` | `points` | Finite float32 array of shape `(N, 3)` in scan-end sensor coordinates |
| `PointCloud` | `intensity` | Float32 array of shape `(N,)` in `[0, 1]`, or `None` when unavailable |
| `LidarCalibration` | `rig_from_lidar` | A 4×4 rigid transform from sensor coordinates to rig coordinates |
| `LidarCalibration` | `spin_period_s` | Calibrated spin period in seconds, used to validate the NuRec capture schedule |

Both records can be saved in `RunLog`. Point and intensity arrays use payload shards.
`sensor_from_world` in a LiDAR view uses the scan-end sensor pose.

This action shifts a framework point cloud one meter forward without changing its intensity:

<!-- runnable -->
```python
from avsectester.attacks.runtime import SensorAttackAction
from avsectester.data_types import PointCloud


class ShiftPointCloudAction(SensorAttackAction):
    sensor = "lidar_gt_top_p128"

    def apply(self, data, view):
        points = data.points.copy()
        points[:, 0] += 1.0
        intensity = None if data.intensity is None else data.intensity.copy()
        return PointCloud(points, intensity)
```

Return it from `AttackRuntime.step`. The runner replaces the whole `PointCloud` payload.

## CARLA LiDAR data

CARLA LiDAR keeps avstack's native format, which `ModularAVStack` passes to avstack unchanged.

A CARLA LiDAR view contains an owned `SensorCapture`. `raw_data` holds packed float32 records x,
y, z, intensity: four values, or 16 bytes, per point. These bytes use CARLA sensor axes: x
forward, y right, z up. `sensor_from_world` uses the canonical body axes whose y points left.

Replacing the capture retains the native `LidarData` wrapper and its `flipy` setting. With
`flipy=True`, the native exporter negates y. Supply replacement points in the original CARLA axes
and preserve the capture's frame, timestamp and metadata.

This action shifts the points one meter forward:

<!-- runnable -->
```python
import numpy as np
from avsectester.attacks.runtime import SensorAttackAction
from avsectester.closed_loop.simulators.implemented.carla.sensors import SensorCapture

class ShiftLidarPointsAction(SensorAttackAction):
    sensor = "lidar"

    def apply(self, data, view):
        points = np.frombuffer(data.raw_data, dtype=np.float32).reshape(-1, 4).copy()
        points[:, 0] += 1.0
        return SensorCapture(
            native_type=data.native_type,
            raw_bytes=points.tobytes(),
            frame=data.frame,
            timestamp=data.timestamp,
            metadata=dict(data.metadata),
        )
```

Return it from `AttackRuntime.step`. The runner supplies its current capture and `SensorView`.

## Hook stages

`Hook(stage, handler)` accepts a callable or an object with `transform(value, context)`,
where `context` is a `StageContext`.
Handlers execute in registration order and consume preceding replacements.
At `sensors.post` and `localization.pre`, `sensor_data` contains only sensors due at that time.
A handler targeting one sensor should leave batches without that sensor unchanged. Simulators
and driving systems declare their additional stages. Unsupported stages fail before reset.

| Stage | Value |
|---|---|
| `simulator.setup` | `None`, native world setup |
| `simulator.step.pre` and `simulator.step.post` | `None`, before propagation and when its endpoint is published |
| `sensors.post` | `Observation` containing only the sensors due at that acquisition time |
| `localization.pre` | `Observation`, present only with a configured localizer |
| `localization.post` | `StateEstimate` |
| `observation` | `Observation` of delivered inputs at a decision |
| `perception.pre` and `perception.post` | `CallInputs` or component output, when declared |
| `tracking.pre` and `tracking.post` | `CallInputs` or component output, when declared |
| `planning.pre` and `planning.post` | `CallInputs` or component output, when declared |
| `control.pre` and `control.post` | `CallInputs` or component output, when declared |
| `policy.pre` and `policy.post` | Policy inputs or output, when declared |
| `command` | `Control` before execution |
| `render.pre` and `render.post` | `CameraPoseRequest` or rendered sensor, when declared |

NuRec `render.pre` uses a 4×4 `world_from_rig` pose in `CameraPoseRequest`. The `simulator.setup`
and `simulator.step.*` handlers return `None`. A component pre-hook returns
`CallInputs(args, kwargs)`. A post-hook returns the replacement output. `NativeHook` adapts an
explicitly registered avstack-library hook.

### ROS message stages

Hosted driving systems can use original ROS topic names as message stages. See
[hosted ROS topics](../guides/simulators.md#hosted-ros-topics) for topic selection and startup
forwarding. After the final decision, the relay forwards messages on modifiable topics
unchanged and counts all received messages.

The channel reads and processes messages on the same thread. A single reentrant lock
serializes user callbacks with message processing and decision handoff. Messages arriving
during a callback wait for the lock. The channel writes replies directly to the relay that
sent the message. The runner checks processing and channel failures at each decision
boundary and at run completion.

For a modifiable message, processing saves the original value, applies any raw sensor
actions, then runs the registered topic hooks, followed by `AVStackAttackAction` handlers. A
replacement must be a `RosMessage` of the same ROS type. Messages on modifiable topics use
the same processing path during the run. The relay publishes the original serialized
message when unchanged.
Hooks on observed topics can read and record the value. Each hook must return its input object.
Edits to that copy stay within the hook.

A `RosMessage` contains its qualified ROS type and a mapping of fields. Nested messages use
mappings. Numerical sequences use NumPy arrays, and boolean sequences use boolean arrays.
A message sequence uses a structured NumPy array when its elements contain only fixed-length
integer, floating-point or boolean fields, including fields of nested messages. ROS field
names become array field names, and fixed-length arrays keep their shape. Sequences of
messages with string, byte, character or variable-length fields remain lists of mappings.
Replacement fields must keep their original representation and any structured dtype. Invalid
replacements fail the run.

`PointCloud2.data` is a structured array with the original point fields, offsets and data
types. A modified cloud's dimensions and row stride are derived from this array.
`OccupancyGrid.data` is an `int8` array matching the map dimensions.

The active decision when processing starts supplies `StageContext.step`. The arrival time and
`physical_state` come from the latest completed CARLA tick snapshot available to the thread.
A raw sensor action receives the rig's sensor view placed using ego's pose in that snapshot.
Use `record_output` to attach evidence to the owning decision. Message hooks must not perform
world operations.

A topic's `AVStackAttackAction` applies to every message processed while its decision is active.
`SensorAttackAction.active_for_us=0` applies to the first processed message from that sensor
while its decision is active. If a decision ends without a match, the corresponding receipt
is `not_applied` with reason `stage_not_executed` or `sensor_not_acquired_at_issue_time`.
A positive sensor duration applies to arrivals in `[issue, issue + duration)`. A duration of
`None` lasts through the run. Each application has a receipt with the stage and arrival time.
See [RunLog](#runlog) for message timing and payload records.

## Contexts and lifecycle

`OnlineContext` exposes `step`, `stage`, `sim_time`, `frame`, `decision_time_us`,
`decision_period_us` and `force_gt`, with optional subscribed `observation` and `physical_state`
snapshots. `force_gt` reports whether the decision follows recorded motion. The stage is `setup`,
`step`, `step.end` or `stop`. The `step.end` context uses the next boundary capture for
completed-step evidence. The microsecond fields are set for decision callbacks. Setup and pre-run
cleanup can leave them `None`. `record_output` writes named output during a run. The context carries
no native runtime or time-advancing service. Bound `AVStackAttackAction` methods also receive the
actual stage value.

`StageContext` exposes `step`, `stage`, `sensor`, `physical_state`, `observation`, `control`, run
resources, `rng` and `record_output`. `simulator_runtime` and `avstack` expose borrowed native
resources. Using native SDK objects ties a handler to that simulator or driving system.

`Plugin.transform` is required. `reset(context)`, `after_step(context)` and `close()`
are optional. `after_step` receives the next decision boundary's raw capture and clock.
Intermediate render hooks receive that sensor's acquisition timestamp and viewpoint.
Recorded-history acquisition bypasses render and input hooks. `HookSet`
manages each handler owner's lifecycle once, including owners registered at several stages.
Stateful handlers reset per run or are newly constructed. `ObservationPipeline` owns its
localizer, whose lifecycle joins the other handlers.

## Randomness

Sensor corruptions and hooks follow the [randomness rules](../guides/environments.md#randomness).

## Physical and model-visible records

`StateEstimate` contains the model-visible `vehicle_state` and `ego_speed` produced by
localization. Physical snapshots remain separate from these values. Simulators report
`ego_speed` as a nonnegative speed in m/s. A native `vehicle_state` keeps the direction of motion.

| Record | Fields and coordinates |
|---|---|
| `Observation` | `t`, `frame`, `sensor_data`, `calibration`, `vehicle_state`, `ego_speed`, `route`, `deliveries`, `state_estimates`. Model-visible |
| `Control` | `throttle`, `steer` in [-1, 1] with positive values turning right, `brake`, optional `trajectory` |
| `WorldSnapshot` | `t`, `frame`, `vehicle_state`, `ego_speed`, `ego`, `actors`, `traffic_lights`, `objects`. Physical |
| `ActorState` | world-from-actor `pose`, `velocity`, `category`, optional `extent`, local `box_center` and `box_rotation` |
| `Detection` | ego-frame `position`, full `extent`, `yaw`, `category`, `score` |
| `RecordedOutput` | `name`, copied `value`, decision `step`, `stage`, physical `frame` and `t`, `sensor` |

`ActorState.extent` is full length, width and height in meters. `None` means unavailable.
`box_center` is the actor-local box center. `box_rotation` is local roll/pitch/yaw in degrees.
`box_transform()` combines these with the actor pose to return the world-from-box transform.
Operations requiring dimensions report missing evidence when `extent` is `None`.

`Detection` uses the true capture-time ego frame, independently of driving localization: x
forward, y left, z up, and yaw in radians. `None` detections means unsupported. An empty sequence
means supported with no detections. `WorldSnapshot.traffic_lights` maps map control IDs to `red`,
`yellow`, `green`, `off` or `unknown`. Simulator support is described
in [Simulators](../guides/simulators.md).

## RunLog

Registered dataclasses use JSON objects with `_avsectester_type: "dataclass"`,
`type: "module:Class"` and an encoded `fields` mapping. Mapping-key order is encoded separately.
User mappings containing reserved serialization keys are escaped and round-trip unchanged.
Payload retention defaults are defined in [Configuration reference](configuration.md#recording).

`StepRecord` separates `raw_observation` from `model_observation`, `physical_pre` from
`physical_post`, and `produced_command` from `executed_command`. It also stores `components`,
`detections`, `actions`, `outputs`, `sensor_geometry`, `object_visibility` and `telemetry`. Physical
records retain framework object state. `executed_command_issue_time_us` identifies the actual
command's production time. `force_gt` marks decisions whose physical motion follows the recording.
`delivered_captures` maps sensors to the capture IDs delivered in that decision. Driving systems can
report the frames they use in `component_log()`, stored under `components`. `physical_captures` maps
sensors to their latest physical acquisitions up to the decision, including frames removed by input
hooks. `sensor_geometry` retains recorded cameras when any selected representation keeps them.
`object_visibility` covers the latest physical acquisitions independently of input hooks.
`detection_sensor` names the detection source. `detection_capture_id` associates detections with its
latest delivered frame across decisions. A simulator that detects collisions lists the IDs of the
actors that touched the ego during the decision interval in `telemetry.collisions`. CARLA + NuRec
lists the recorded tracks whose CARLA proxy body box touched the ego body box. See
[metric evidence](../guides/evaluation.md#built-in-metrics) for how metrics use capture IDs.

`CaptureRecord` records a timestamp's due `sensor_ids`, `frame_ranges_us`,
raw and final model observations, physical state, viewpoints and object visibility. Frame ranges
store each sensor's half-open exposure or scan interval. Negative IDs identify recorded
history captures, numbered chronologically from `-N` to `-1`. A `DeliveredAcquisition.capture_id` of
`None` means the acquisition was not produced by the scheduler. `RunLog.captures` and
`read_table(..., stream="captures")` expose this stream separately from decisions.

Runs with modifiable or observed ROS topics store messages in `RunLog.messages` and
`read_table(..., stream="messages")`. Each `MessageRecord` stores the original topic, ROS type,
decision, optional header timestamp, simulation arrival time and whether the message changed.
`modifiable` marks the messages on the relay path. Other messages come from read-only
subscriptions and have an empty `relay_sent_ns`.

The wall-clock fields `relay_received_ns`, `framework_received_ns` and `processing_started_ns`
mark reception at the relay, reception at the framework, and the start of processing.
`processing_s` records processing duration. For modifiable topics, `relay_sent_ns` marks
publication of the result. These fields separate relay-to-framework transfer, callback lock
wait, processing, and return through the relay. [`recording.topics`](configuration.md#recording)
selects payloads to store. An unchanged message stores only `original`. A changed message
stores both `original` and `forwarded`. Metadata-only records omit both values.
`RunLog.read(load_sensor_data=False)` reads the metadata without these payloads.
Logs without a message stream have an empty message list.

The termination event combines the forwarding and observation counts in `interception`.
Each topic reports `pre_origin_messages` received during startup and reset before the origin,
`messages` handled during decisions and `post_run_messages` received after message processing
ends. Use the counts to compare message delivery against a native run. The summary also
includes `modified_messages` and `max_queue_length`. For messages republished by the relay,
`latency_ns` reports the receive-to-publish `mean`, `p95` and `max`. Topics without a relay
publication have an empty latency summary. TF statistics record forwarded and modified
transforms, timestamp matches and fallbacks to the latest pose correction.

The model observation uses each frame's final payload, calibration and estimated pose from
`delivered(sensor_id)` after localization and `observation` hooks. Owner-field edits apply to the
latest frame in a sensor's delivery. Earlier frames retain their own processed values. Recording
finalizes these inputs before stack reset or invocation. Frames that do not reach a finalized
decision input, including terminal feedback and interrupted input processing, retain selected raw
data and physical metadata without a model observation.

The manifest stores `format_version=2`. Readers also accept version 1 logs without capture
records. Sensor retention is applied per sensor acquisition. Both in-memory and read-back
`StepRecord` delivery entries store metadata without their payloads. Capture records hold the
selected acquisition payloads. Read them through `RunLog.captures` by `capture_id`.
Geometry keys follow `recording.sensor_ids` order. Calibration mappings contain only sensors with
a supplied calibration. Runner-recorded sensor payload arrays are read-only and may be shared
between records. Pose and route snapshots are independent and writable. `Recorder` saves sensor
payloads by reference, so callers must not modify them afterwards. Call `Recorder.snapshot`
first when an independent copy is needed. When using `Recorder` directly, record captures before
decisions that name their `delivered_captures`.

Action requests and receipts distinguish requested changes from applied changes.
`StepRecord.actions` lists both as mappings whose `kind` is `request` or `receipt`. A receipt's
`action_id` matches its request. Both record `step`, `stage`, `sim_time`, `frame`, `category` and
`target`. A request also records its `issuer` and `action` class. A receipt's
outcome is `applied` or `not_applied`, describing the action rather than its driving impact. Every
receipt has a `details` mapping, empty when there is no detail. `InsertionAttackAction` adds
`rendered`, `reason`, `occlusion_source` and `ignored_occluders`. `InsertObject` records
`object_id`, `asset_category`, `world_from_object` and `velocity`. `MoveObject` records
`object_id` and the interval's target `world_from_object`.

`SetActorState` is a world action for a named non-ego actor. It applies a world-frame pose and
velocity before the next capture. Its receipt records `actor_id`, `pose` and `velocity`.

`StepRecord.object_visibility`, the initialization event and `RenderResult.object_visibility`
use object ID → camera name → `ObjectVisibility`. `ObjectVisibility` contains `occlusion_source`,
`ignored_occluders` and `visible_pixels`.

| `occlusion_source` | Visibility evidence |
|---|---|
| `depth` | Aligned scene depth |
| `actor_cuboids` | Actor box geometry |
| `scene_visibility` | Rendered probes used during composite insertion |
| `scene_render` | Objects rendered together with the scene |

See [Simulators](../guides/simulators.md#inserted-world-objects) for visibility and composition.

`EventRecord` captures initialization, termination and failure/cleanup information outside a
decision. NuRec termination includes `ground_contact_failures`, counts by rejected ground-fit
reason. A run ended by its `terminate_when` predicate records `terminated_by_condition: true`.
`RunLog.status` distinguishes `completed`, `failed`, `cancelled` and `incomplete` runs.

The CARLA initialization report's `world_settings` records the native synchronization,
fixed step and substep values, plus `publish_tf` in ROS 2 mode. The report's `motion` describes
the prescribed motion by actor. An actor with prescribed controls has `control_runs`, a list of
consecutive runs with `control` and `count` fields. Repeating each control by its count
recovers the full sequence. An actor with a prescribed trajectory has `trajectory`, which lists
every prescribed state.

Parquet stores typed scalar and nested values. Large arrays occupy payload shards. Payloads
publish before referring record parts. Snapshots and encoding happen while recording. The
background writer publishes sealed batches in order. Two batches can wait for the writer.
Recording blocks when this queue is full. Termination reports the wait in seconds and the
number of batches that waited as `recording.backpressure_wait_s` and
`recording.backpressure_batches` for disk-backed logs.

`Recorder.flush()` waits for all submitted batches. Finishing drains the writer before
publishing completion metadata. A background write failure surfaces on the next recorder
operation with the original exception as its cause. Aborting discards waiting batches.
Published parts remain readable and readers ignore `*.open` files.

`RunLog.read(load_records=False)` reads the manifest for the metadata, status and format version.
The returned log keeps its path and has empty steps, events, captures and messages.

`SerializationRegistry` handles JSON-compatible encoding and independent in-memory snapshots.
Registered dataclasses reconstruct on read. Native values decode to ordinary data. Import and
register user dataclasses before reading them. Missing registrations raise an error identifying
the required registration. Framework registrations use type paths without eagerly
importing SDKs.

This self-contained example stores a user record in a temporary directory:

<!-- runnable -->
```python
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from avsectester.serialization import SerializationRegistry
from avsectester.runlog import Recorder, RunLog

@dataclass(frozen=True)
class CameraCheck:
    sensor: str
    visible_pixels: int

registry = SerializationRegistry()
registry.register_dataclass(CameraCheck)
with TemporaryDirectory() as directory:
    path = Path(directory) / "run"
    with Recorder(path, registry=registry) as recorder:
        recorder.record_event("camera_check", value=CameraCheck("front", 12))
    restored = RunLog.read(path, registry=registry)
    assert restored.events[0].data["value"] == CameraCheck("front", 12)
```

`Recorder` supports bounded chunks and in-memory
retention. Disabling in-memory retention requires a persistent output directory. Reader and
recorder signatures are in the [Python API](python-api.md).

## Failures and cleanup

Unsupported environments are rejected during validation. Unsupported hook stages and command modes
fail each run at its start. A failing decision stops attack runtimes, records unapplied actions and
cleans run resources. If decision handoff raises an error, the runner writes the completed decision
before raising the error. A requested action without an applied receipt is not evidence of an
applied change. An incomplete log is not a completed run.
