# Architecture

> **Audience:** Experiment authors and contributors.
>
> **Outcome:** Choose a simulation option and understand framework components, dependency layers
> and isolation.
>
> **Prerequisites:** None.

![Framework architecture](../assets/architecture.svg)

## Simulation options

Each option is named after its simulator, which owns physics and the clock, and its scenes.
AlpaSim in these names is the framework's runtime ported from AlpaSim, not AlpaSim itself.

| Option | Simulator | Scenes | Rendering | Strengths |
|---|---|---|---|---|
| AlpaSim + NuRec | AlpaSim | Real-world drives reconstructed with NuRec | NuRec | Real-world data and the lightest setup. Suits AI model research and fits end-to-end and custom modular driving systems best |
| CARLA + CARLA scenarios | CARLA | Scenarios built on CARLA maps | CARLA | The most customizable scenarios, built on any CARLA map. Hosts Autoware through CARLA's official native ROS 2 integration for research on asynchronous driving systems |
| CARLA + NuRec | CARLA | Real-world drives reconstructed with NuRec | NuRec | CARLA vehicle physics with recorded traffic as solid obstacles |

[Supported configurations](#supported-configurations) lists the driving systems of each option.

### CARLA + NuRec limitations

CARLA builds the world from the OpenDRIVE map of each NuRec scene and drives vehicles on that road
surface, not on the reconstructed ground.

- Some scenes cannot be used because CARLA rejects their OpenDRIVE map or crashes while building
  the world. Repairing the map recovers some of them.
- Where the OpenDRIVE road surface departs from the reconstructed ground, the ego's height, roll
  and pitch shift the rendered camera views. These errors are larger than in AlpaSim + NuRec.
- In some scenes the ego cannot spawn, leaves the road or overturns.
- The OpenDRIVE map lacks many lanes of the recorded lane map, which can prevent ego spawning
  or leave a recorded route without a drivable surface.
- CARLA places generic props for map objects. The props differ in shape from the recorded objects
  and act as solid obstacles even though they are absent from NRE imagery.
- Vehicles use the closest CARLA blueprint, so their collision and obstacle shapes differ from the
  recorded vehicles. Vehicles longer than every blueprint, such as trucks with trailers, are
  shortened.
- Trajectories are tracked by CARLA's official controller, which follows only the speed of the
  current trajectory segment. A driving system that replans every decision therefore executes
  planned braking only weakly. In the stop-sign patch examples the ego crosses the stop line
  without stopping, so attack success cannot be measured.

## Components

AVSecTester combines recorded data or scenario recipes, a simulator, a driving system and
attacks. Each simulator and driving-system integration retains its native implementation.

| Component | Responsibility |
|---|---|
| `Dataset` | Recorded frames, recipes and semantic maps |
| `Simulator` | Reusable settings and capability declarations |
| `SimulatorRuntime` | One active world, clock, actors and sensor captures |
| `AVStack` | Driving inference and per-run history |
| `ObservationPipeline` | Model-visible sensor processing, localization and observation hooks |
| `DrivingAdapter` | `AVStack` construction and component/scorer bindings |
| `Attack` | Parameters, target requirements and offline preparation |
| `AttackRuntime` | One run's online phase |
| `ClosedLoopServices` | Isolated sensor, render, component and rollout requests |
| `SegmentSelector` | Chooses scenario windows and targets before preparation |
| `SelectionView` | One scenario's timeline, map, calibration and clean render access |
| `Experiment` | Preparation, treatment execution and persistence |
| `HookSet` | Ordered callbacks, lifecycle and run-scoped random generators |
| `RunLog` | Independent step and event snapshots |
| `Metric` | Measurements from recorded comparison groups |

The [runtime reference](../reference/runtime.md) defines decision order and recorded evidence.
The [Python API](../reference/python-api.md) lists public modules and contracts.

## Terms

| Term | Meaning |
|---|---|
| Scenario | One dataset scene or simulator recipe |
| Segment | A scenario window with an optional typed target and partition |
| Unit | One segment from the shared segment set |
| Treatment | A named attack/environment setting |
| Comparison group | A unit, seed and repeat with the applicable treatments |
| Offline phase | Preparation of artifacts before execution. It may be a no-op |
| Online phase | An `AttackRuntime`'s setup, step and stop lifecycle. It may be a no-op |
| Attack action | A modification requested by an attacker |
| Command | A driving-system output or the command executed by the simulator |
| Attack impact | A measured consequence for driving |
| Artifact | Prepared data reused by online phases |
| Environment | World settings and sensor corruptions |
| Unattacked treatment | A treatment with no enabled attack |
| NRE | NVIDIA Neural Rendering Engine |
| CATK | [Closest Among Top-K](https://research.nvidia.com/labs/aspire/publication/zhang.karkus.etal.cvpr2025/) |

See [attacks](../guides/attacks.md) for implementing the two phases and
[evaluation](../guides/evaluation.md) for comparing treatments.

## Code layout and dependencies

Paths are relative to `avsectester/`.

| Directory | Responsibility |
|---|---|
| `./` | Shared records, validation, serialization, array copies, type paths and CLI entry points |
| `geometry/` | Camera models, LiDAR calibration, poses, polylines, projection and ray/mesh geometry |
| `datasets/` | Dataset contracts, frame references and scenario starts |
| `datasets/implemented/` | CARLA recipes with scripted maneuver specifications and offline Scenic generation, and NuRec recordings |
| `maps/` | Semantic records and map readers |
| `rendering/` | Assets, surfaces, textures, harmonizers and composition |
| `closed_loop/` | Hooks, clocks, environments, sensor corruptions, Docker lifecycle, local services and the harmonizer service |
| `closed_loop/ros_interception/` | ROS declarations, socket transport, forwarding and observation processes, message conversion and pose projection |
| `closed_loop/simulators/` | Contracts, dynamics, navigation, ground contact and object composition |
| `closed_loop/simulators/messages.py` | Message-stage and relay transport contracts for simulators |
| `closed_loop/simulators/implemented/carla/` | Shared CARLA world, scripted and prescribed actor control, native sensors, and hosted driving systems |
| `closed_loop/simulators/implemented/nurec/` | Shared NuRec scene, NRE rendering, and AlpaSim-style dynamics and traffic |
| `closed_loop/simulators/implemented/carla_nurec/` | Coordinate alignment and recorded proxies for CARLA physics in a NuRec scene |
| `closed_loop/avstacks/` | Driving interfaces, `DrivingAdapter` and the shared sensor cache |
| `closed_loop/avstacks/implemented/` | One package or module per supplied driving system with its adapter, and the shared MMDet scorers |
| `attacks/` | `Attack` contracts and structured `offline_report` outputs |
| `segments/` | Shared scenario windows, generic targets and segment files |
| `attacks/insertion/` | Assets, placements and placement targets, visibility and insertion actions |
| `attacks/optimization/` | Optimization interfaces, algorithms and scorer bindings |
| `runlog/` | Recording and reading steps, events, captures and native messages |
| `execution/` | Runner, services, frame-data caching and native message processing |
| `selection/` | Selector contracts, the selection workflow, partitioning and splits |
| `selection/implemented/` | Window, placement and stop-sign selectors |
| `evaluation/` | Metric contracts, comparison groups, reports and plots |
| `evaluation/implemented/` | General and stop-line metrics |
| `attacks/implemented/` | One concrete attack per `snake_case` class directory |
| `experiment/` | Configuration, preparation, execution and saved outputs |

Component package initializers expose contracts only. Import implementations from their modules
under `implemented/`. User implementations live in their own packages. See
[driving systems](../guides/driving-systems.md) and [attacks](../guides/attacks.md).

### Dependency layers

Internal imports point to the same layer or a lower layer, including imports inside functions.
The declared type-only exception below permits annotations without a runtime dependency.

| Layer | Modules | Allowed internal imports |
|---|---|---|
| L0 | `geometry/`, `validation.py`, `type_paths.py`, `structured_arrays.py`, `serialization.py`, `logging_config.py` | L0 |
| L0′ | `data_types.py` | L0–L0′ |
| L1 | `datasets/`, `maps/`, `rendering/` | L0–L1 |
| L2 | `closed_loop/` | L0–L2 |
| L3 | `segments/` | L0–L3 |
| L3′ | `attacks/`, `runlog/` | L0–L3′ |
| L4 | `execution/` | L0–L4 |
| L5 | `selection/` | L0–L5 |
| L6 | `evaluation/` | L0–L6 |
| L7 | `attacks/implemented/` | L0–L7 |
| L8 | `experiment/` | L0–L8 |
| L9 | `cli.py` | L0–L9 |

| Importer | Imported module | Condition |
|---|---|---|
| `avsectester.attacks.attack` | `avsectester.execution.services` | `TYPE_CHECKING` |

Map readers do not depend on datasets. Rendering does not depend on simulators or attacks.
Within L2, the ROS socket transport implements the simulator's message channel contract.
The CARLA + NuRec integration uses the CARLA and NuRec packages. Those two packages are independent.
Generic attack tools do not import concrete attacks, and concrete attacks do not import one
another. Optional SDK, model and GPU imports stay inside their owning implementations.
The top-level `leaderboard/` package is an application of the framework. It uses only the public
API, and the framework never imports it.

## Supported configurations

The supplied [configuration list](../examples/README.md) contains these combinations.

| `Dataset` | `Simulator` | Driving system |
|---|---|---|
| `CarlaDataset` | `CarlaSimulator` | `ModularAVStack` |
| `CarlaDataset` | `CarlaSimulator` | `CameraForwardCollisionAVStack` |
| `CarlaDataset` | `CarlaSimulator` | `ExternalAVStack` with `AutowareDrivingSystem` |
| `NuRecDataset` | `NuRecSimulator` | `AlpamayoAVStack` |
| `NuRecDataset` | `NuRecSimulator` | `RuleBasedAVStack` |
| `NuRecDataset` | `NuRecSimulator` | `OpenpilotAVStack` |
| `NuRecDataset` | `CarlaNuRecSimulator` | `AlpamayoAVStack` |
| `NuRecDataset` | `CarlaNuRecSimulator` | `RuleBasedAVStack` |

NuRec can collect LiDAR alongside cameras without changing the selected driving system. See
[NuRec LiDAR](../guides/simulators.md#lidar).

Reactive NuRec traffic is optional. See
[simulator behavior](../guides/simulators.md#reactive-traffic).

## World ownership

A runtime's `world_key` identifies its mutable world. Runtimes sharing an external world use the
same key. Within a process, `claim_world` permits nested claims by the same owner and rejects
another owner immediately. The caller closes native resources before releasing its claim.

`exclusive` also rejects nested operations on the same runtime. Claims do not coordinate
separate processes. See the
[runtime contracts](../reference/python-api.md#avsectesterclosed_loopsimulatorsbase).

## Isolation and comparison

Isolation means a run has its own runtime state and recorded snapshots.
Comparison groups are defined in [Terms](#terms).

See [experiment workflows](../guides/experiments.md#treatments-and-common-origins) for resource
scopes and [evaluation](../guides/evaluation.md) for grouping and measurements.

## Next steps

Follow [Experiments](../guides/experiments.md) to prepare and execute a comparison, or
[Contributing](../development/contributing.md) to extend the framework.
