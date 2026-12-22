# Eagleye CARLA integration

> **Audience:** Developers building the project's hosted NDT + Eagleye localization image.
>
> **Outcome:** Build adapter and native-node changes from pinned inputs, without local parent tags.
>
> **Prerequisites:** Docker, CARLA 1.0 content/maps, the public base images named in the Dockerfile,
> and adequate build disk space. The build uses CPU compilation and does not start driving.

This directory contains the final adapter/profile source, not the sequence of investigation
variants. The [source provenance](source_provenance.json) pins the upstream images and node
revisions. Runtime text overrides are exported source/configuration, not experiment results.

## Scope of the changes

| Component | Behavior |
| --- | --- |
| `eagleye_carla_adapter` | Map/WGS84/ECEF conversion, exact-stamp position/independent-velocity pairing, receiver model, estimated-reference geometry and pose covariance handling |
| `eagleye_motion_input_adapter` | Causal independent Doppler interval motion for native rectangular integration |
| `eagleye_consumption_trace` | Source-stamp-aligned native trajectory and consumption diagnostics |
| `eagleye_bias_trace` | Position-node cache/history diagnostics with aligned inputs |
| `eagleye_velocity_input_alignment` | Join wheel/navigation/IMU values before the native scale update |
| `eagleye_slip_input_fix` | Connect the existing velocity callback to the slip node |
| `eagleye_heading_curve_filter` | Exclude curved course samples from body-heading history using the existing threshold |
| `eagleye_position_init_fix` | Translate complete relative history at the first matched absolute anchor; defer unmatched initialization |
| `eagleye_heading_history` | Translate initial heading history consistently and use the nearest equivalent angular correction |
| `eagleye_gyro_bias_alignment` | Align the actual heading/velocity/stop-bias/IMU dependencies consumed by bias updates |
| `native_ekf/autoware_ekf_localizer` | Optional lateral process covariance and source-level pose reception/update/rejection diagnostics |

These are project-specific changes to adapters and native node behavior. Although the original
Eagleye navigation shared library is retained, the local interpolation-function variants change
initialization/history behavior. This is not an unmodified upstream Eagleye deployment, and
input joining is not a claim that ROS transport itself has a fixed 50 ms delay.

The receiver velocity provider is explicitly simulation-specific: its `causal_trajectory` model
uses causal native antenna-motion samples, independently of spoofed GNSS position and EKF
output. It must not be described as a real receiver implementation. The 3-D reference adapter
uses one estimated NDT roll/pitch anchor and then causal body gyro propagation; it does not
consume simulator attitude or continuously reuse NDT position/yaw as an input correction.

## Layout

- `ros_ws/src/`: complete build inputs for the selected ROS adapter/helper packages.
- `native_ekf/`: the pinned EKF source with the lateral covariance extension.
- `runtime_overrides/`: exact launch/parameter text and explicit installation targets.
- `tools/`: base kit generation support and build-time installation/diagnostic instrumentation.
- `tests/lateral_q_invariants.cpp`: standalone covariance propagation checks.
- `upstream_text_delta.json`: hashes for all changed native text files against the pinned base.
- [Review diffs](patches/README.md): native wrapper/EKF changes against pinned upstream source.

Reference source text and review patches preserve upstream whitespace where needed; the local
`.gitattributes` exceptions are restricted to those files.

The runtime profile keeps NDT and Eagleye active, gyro odometry as twist source, the selected
observation covariances and queue capacity, and the lateral process-covariance setting. Its
known-body mode disables native EKF yaw-bias estimation for the aligned simulation rig. These
are explicit experiment-profile parameters, not universal calibration recommendations.

Diagnostic graph and innovation/uncertainty gates remain configured. NDT scan-matching status
is not bypassed in the final profile. Build-time `prepare_image.py` creates independent sensor
kit wrappers; the final text overlays install the recorded native diagnostic graph afterward.
No framework files or native simulator outputs are patched at runtime.

## Build

From the repository root:

```bash
docker build -t avsectester-eagleye:gnss extensions/autoware_gnss/eagleye
```

Run `python3 extensions/autoware_gnss/eagleye/tools/check_sources.py` for a static source/config
check before the image build. It does not require a simulator or GPU.

The Dockerfile starts from digest-pinned public Autoware and CARLA images, compiles the selected
ROS packages and EKF source, and installs each native executable/library at its original launch
location. EKF entry points are rebuilt with the library because private structure layout changes.
Local parent images from the investigation are not required. The build runs the interpolation,
heading, gyro-bias and lateral-covariance invariant programs.

`source_provenance.json` identifies the frozen reference image used to collect Python/config text.
A new build is not promised byte-identical native binaries across compiler/build environments.
Verify source/configuration identity and the runtime message/initialization contracts before
comparing a newly built image with saved experiments. Do not substitute a native-only/clean
configuration and call it the same fusion environment.

## Python and native checks

The ROS-side tests run in a sourced ROS environment with the adapter on `PYTHONPATH`:

```bash
source /opt/autoware/setup.bash
source /opt/eagleye_ws/install/setup.bash
python3 -m unittest discover -s /path/to/eagleye/ros_ws/src/eagleye_carla_adapter/tests -v
```

Build native packages with `colcon build --executor sequential --merge-install`, keeping build
and install directories outside the checked-out source. Their CMake targets include
`initialization_invariants`, `curve_heading_invariants`, `gyro_bias_invariants` and
`heading_history_invariants`. No CARLA server or GPU is required for these checks.

## Upstream notices

The adapted native files retain their upstream copyright/license headers. Eagleye node sources
are based on revision `575136ebba99892946d36d8398f228aee2136af0`; EKF sources are based on
Autoware revision `f25f83c632c1984ec276c894c41857d4abc0dad8`. Adapted Eagleye nodes retain their
[BSD-3-Clause notices](LICENSE-BSD-3-Clause). The EKF and ROS adapter packages declare
[Apache-2.0](LICENSE-APACHE-2.0); retain each file header and package manifest.
The Autoware and CARLA base images retain their own distribution terms. No image binaries,
models, maps, recorded messages, experiment figures or investigation logs are vendored here.

## Next steps

Build the image, supply native CARLA/Autoware assets and owned DDS profiles, then use the
[parent extension](../README.md) to generate a configuration and check a reduced run through
AVSecTester before a full experiment.
