# Native source review diffs

The two patch files make the native changes reviewable against their pinned upstream versions.
The Dockerfile builds the complete curated packages rather than applying these review diffs.

- `eagleye_wrappers.patch` compares the eight native node wrappers with Eagleye revision
  `575136ebba99892946d36d8398f228aee2136af0`. The source mapping records each baseline and curated
  hash. Added headers and local interpolation/heading implementations live beside the wrappers
  in `../ros_ws/src/`; the wrapper patch alone is not a complete upstream build change.
- `ekf_lateral_process_covariance.patch` compares EKF source with Autoware revision
  `f25f83c632c1984ec276c894c41857d4abc0dad8`. The separate build-time `add_pose_trace.py` adds
  diagnostic logging afterward and checks the expected input-source hash first.

Local interpolation initialization/history changes must not be described as diagnostics only.
Observation R, process Q, queue configuration and the known-body yaw-bias flag are explicit
runtime profile choices, separate from the receiver's physical noise.
