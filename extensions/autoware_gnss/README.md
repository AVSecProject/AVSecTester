# Autoware GNSS extension

> **Audience:** Users running hosted Autoware GNSS experiments through AVSecTester.
>
> **Outcome:** Configure position-only offsets and measure physical route deviation.
>
> **Prerequisites:** The [hosted Autoware setup](../../docs/examples/hosted-autoware.md),
> CARLA 1.0 maps/assets, the [Eagleye image](eagleye/README.md), and Python 3.11 for AVSecTester.

This user-owned package connects through the public attack, ROS-message hook, metric and CLI
interfaces. It does not replace framework evaluation, patch the framework at runtime, or feed
spoofed position back as physical ground truth. The ROS-side adapter uses Python 3.12 inside its
own image; it is separate from this Python 3.11 framework extension.

## Files and profiles

- `gnss_autoware/attacks.py`: fixed position-only GNSS translation and shared runtime support.
- `gnss_autoware/fusionripper.py`: `FusionRipperAttack` and `FusionRipperRuntime`, with a constant
  profiling phase followed by feedback-triggered exponential growth.
- `gnss_autoware/sensor_noise.py`: horizontal receiver noise and its added message covariance.
- `gnss_autoware/straight_metrics.py`: physical box-center distance to a verified native route.
- `gnss_autoware/traffic_lights_timed.py`: selected CARLA junction signal phases.
- `eagleye/`: ROS adapter, native node changes, pinned configuration and image build sources.

| Template | Constant phase | Transition | Cap |
| --- | --- | --- | --- |
| `configs/fixed_offset.yaml` | 1.7 m | Disabled by a large feedback threshold | 1.7 m |
| `configs/fusionripper.yaml` | 1.7 m | Physical lateral distance reaches 0.295 m | 5 m |
| `configs/exponential_uncapped.yaml` | 1.7 m | Same threshold | `null`, no cap |

The fixed-reference template intentionally uses the same runtime and station-based activation as
FusionRipper, with its transition disabled. `ConstantGnssOffsetAttack` is also available for
source-time-only constant windows. The templates do not start exponential growth at frame zero.

## Constant-to-exponential behavior

The offset activates at station -40 m relative to straight entry. Only physical box-center
feedback inside station 10-160 m can trigger growth. After that latch, every fresh 50 ms source
slot multiplies the nominal offset by `growth_factor: 1.05`. The first aggressive amplitude is
therefore 1.7 * 1.05 = 1.785 m. Duplicate messages keep their original action and do not advance
the profile. Fresh out-of-order source stamps are rejected.

`max_offset_m: 5.0` clips the nominal amplitude; `null` removes that cap. The cap does not include
the attacker's separate localization-noise sample. Unbounded exponential growth can eventually
overflow; non-finite amplitudes raise an error rather than silently wrapping or clipping.

The offset follows the fixed route's left normal for `direction: 1`. It changes map-frame GNSS
position only. Header, orientation, height and existing covariance remain unchanged by the
attack. Independent Doppler velocity is not computed from the spoofed positions and is not
spoofed by this action. Positive observed-position offset does not imply the vehicle steers in
the same direction.

## Noise and metric settings

The supplied rig has LiDAR range standard deviation 0.020 m. The GNSS hook adds per-axis XY
standard deviation 0.007071 m, a horizontal RMS of 0.010 m, and the corresponding covariance.
The attacker localization term is horizontal RMS 0.054 m, or 0.03818 m per axis, drawn with seed
819. These are distinct sensor/attacker errors, not an instruction to set EKF R or Q to their sum.
No unspecified ba-local 0.008 term is added.

The primary route-distance window is station 10-160 m with speed > 2.78 m/s. The metric uses
physical box center rather than localization error or a subtraction of two trajectories. An
incomplete window retains an observed partial peak but returns unavailable median/P95/max.
MRM and route-arrival telemetry are retained. The 0.295 m trigger is not a lane boundary.

`assets/routes/route2.json` is fixed Town10HD planned-route geometry used as an input, not a
recorded vehicle trajectory. The route audit must match both the RunLog and native container,
and its lanelet sequence must match that input before scores are available.

## Prepare an experiment

Run these commands from the repository root in the normal AVSecTester Python 3.11 environment.
Keep the normal CARLA server/experiment setup from the hosted Autoware guide. Select an unused
GPU, ROS domain, CARLA port and traffic-manager port; configure the server with the same domain
and CARLA port as the generated configuration.

```bash
export PYTHONPATH="$PWD/extensions/autoware_gnss:$PYTHONPATH"
python extensions/autoware_gnss/tools/prepare_configuration.py \
  extensions/autoware_gnss/configs/fusionripper.yaml \
  --assets-directory /path/to/carla-autoware-assets \
  --autoware-data-directory /path/to/autoware-1.9.0 \
  --dds-directory /path/to/owned-dds-profiles \
  --output-root /path/to/experiment-output \
  --gpu 0 --ros-domain-id 99 --carla-port 2480 --traffic-manager-port 8480
```

Create an owned assets overlay from an existing native map directory:

```bash
python extensions/autoware_gnss/tools/prepare_assets.py \
  --native-map-directory /path/to/native/map_tools/maps/Town10HD \
  --output /path/to/carla-autoware-assets
```

The overlay links the external map and copies the committed traffic-light source/publisher pair
into `run/`, preserving this profile's 3 s wall-age bound and UNKNOWN fallback. It refuses to
overwrite an existing assets directory. Map downloads, model weights and machine-specific DDS
profiles remain external inputs. Preserve the source/publisher pair and its wall-age policy when
comparing runs. The two DDS files must be `cyclonedds.xml` and
`fastdds_profile.xml`; they must select an interface valid on the chosen host.

The preparer writes a fresh `experiment.yaml` and binds route-audit paths, outputs, initialization
cache, native sessions, GPU and ports together. It never starts driving. Templates preserve the
240 s / 4800-decision recipe and its 4801 stationary reference states. Configuration relocation
changes paths, image tag and selected host resources, not localization/noise/attack settings.
For a reduced check, copy a template and shorten both decision budgets, its stationary reference
sequence and attack duration consistently before generating the host-specific configuration.

## Run through the public CLI

```bash
python extensions/autoware_gnss/tools/run_experiment.py \
  --config /path/to/experiment-output/fusionripper/experiment.yaml
```

The launcher invokes `avsectester run` and observes the initial native route in its newly created,
owned Autoware container. It writes a run-bound audit before framework scoring. It does not
change controls, localization topics or diagnostic thresholds. Both preparation and launch tools
support `--dry-run`; the launcher requires a fresh dedicated native-session directory.

Open the framework's `evaluation_report.html` and `evaluation/runs.csv` for scores. Source-time
outputs named `gnss.adaptive.apply` record profiling/growth, physical feedback, source stamps,
noise, before/after values, cap state and duplicates. All outputs and reports remain outside
this extension's source tree.

## Tests

```bash
PYTHONPATH="$PWD/extensions/autoware_gnss:$PWD" \
  python -m pytest -q extensions/autoware_gnss/tests
```

These tests use synthetic records and do not start CARLA, ROS or a GPU. See the Eagleye README
for its separate ROS/native build checks. The base framework's stationary initialization repair
is in its normal simulator tests and documentation.

## Next steps

Prepare the hosted environment, check a reduced configuration, then run only the conditions
needed for the question. Keep safety gates, MRM, R/Q and the declared score window fixed during
an offset comparison. This source package includes no experimental results or raw RunLogs.
