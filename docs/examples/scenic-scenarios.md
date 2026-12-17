# Scenic scenarios for CARLA

> **Audience:** Users generating and running CARLA recipe datasets.
>
> **Outcome:** Sample Scenic programs offline and inspect scripted maneuvers in a CARLA run.
>
> **Prerequisites:** [CARLA](../getting-started/installation.md#carla-environment) with PointPillars
> weights and the [Scenic environment](../getting-started/installation.md#scenic-environment).

## Export the map

With the CARLA server and experiment service running, export the Town10HD map. Replace
`2000` with your server's `CARLA_RPC_PORT` if you configured a different port.

```bash
docker compose exec carla-experiment python -m scripts.preparation.export_carla_maps \
  --host 127.0.0.1 --port 2000 --town Town10HD_Opt --output data/carla_maps
```

## Generate recipes

The bundled dataset uses the cut-in and stop-sign programs. Start with one sample per
program to check your setup. Run the following from the checkout root.

```bash
mkdir -p tmp/scenic_example
docker compose run --rm scenic scenic generate \
  scenarios/carla/cut_in.scenic scenarios/carla/stop_sign_intersection.scenic \
  --template scenarios/carla/town10hd_recipe.yaml --map-directory data/carla_maps \
  --count 1 --seed 0 --output tmp/scenic_example/dataset.yaml
```

The generated `CarlaDataset` component holds every sampled value and references the exported map.

### Write a Scenic program

Use the [Scenic program conventions](../guides/datasets.md#generate-carla-recipes-with-scenic)
to define the nominal ego route, vehicle spawns and scripted maneuvers. Keep scenario geometry
in the program. Evaluation windows and targets are chosen afterward by a
[segment selector](../guides/segments.md), so experiments can reuse the same recipes.

The stop-sign program ends the nominal route at the stop line. The supplied CARLA driving
systems do not respond to stop signs, so there is no supplied CARLA stop-sign evaluation run.
Use `scenarios/carla/town10hd_camera_recipe.yaml` to generate recipes with an explicit front
camera mount for geometry-based selection.

## Check a reduced configuration

Copy the [run configuration](../../configs/runs/carla_scenic.yaml) beside the supplied file so
its relative component references stay valid.

```bash
cp configs/runs/carla_scenic.yaml configs/runs/my_carla_scenic.yaml
```

Set `dataset` to `../../tmp/scenic_example/dataset.yaml`. Check that the simulator component
points to your CARLA server and Traffic Manager ports. If they differ from the supplied values,
copy `configs/simulator/carla_navigation.yaml`, set the ports in the copy and reference it.
Copy `configs/selection/carla_scenic.yaml` beside the supplied selection configuration and set
its `dataset` and `simulator` to the same components. Select the windows and set the run's
`segments` path to `../../tmp/scenic_example/segments.json`.

```bash
docker compose exec carla-experiment avsectester segments select \
  configs/selection/my_carla_scenic.yaml --output tmp/scenic_example/segments.json
```

Set `runs.output` to `../../results/my_carla_scenic`. The reduced dataset contains fewer recipes.
The run configuration supplies both treatments, and each recipe keeps its full decision window.

## Run the experiment

```bash
docker compose exec carla-experiment avsectester run configs/runs/my_carla_scenic.yaml
```

CARLA progresses the NPC scripts and the driving system controls the ego. The supplied
driving system drives straight. Use a driving system that follows `Observation.route` or
the configured `ego_goal` to run recipes from `scenarios/carla/unprotected_left_turn.scenic`.

## Inspect the results

Open `evaluation_report.html` in the output directory. `ScenarioRealization` shows whether
all scripted maneuvers triggered. It is unavailable for the stop-sign recipes, which
contain no scripted maneuver. To inspect each maneuver's trigger time, read the
`scripted_driving` field in the RunLog termination event. Use `DrivingMetrics` separately
to compare how the ego drove.

## Next steps

Read [CARLA simulation](../guides/simulators.md#carla) and
[Evaluate experiments](../guides/evaluation.md).
