# Real recorded vehicle vs. ray-cast phantom at the same pose, through PointPillars

Run: `results/_smoke_inject_dense/runs/segment-00000/seed-0/clean`  
Detector: avstack `MMDetObjectDetector3D`, pointpillars / carla-vehicle, decision threshold 0.3.  
The real vehicle's own returns are deleted and the mesh is ray cast at the pose they were fitted to; `removed` is the control with nothing put back; `legacy_additive` gets the real vehicle's own point budget.  
**Scores are comparable to each other only.** The checkpoint was trained on a 32-channel +2.4..-17.6 deg rig at 1.6 m; this rig is 16-channel, +10..-20 deg at 2.03 m.

## Pose refit

| step | yaw [deg] | translation in base_link [m] | shift vs. stored pose | crop pts | fit residual mean / p90 |
|---:|---:|---|---|---:|---|
| 66 | +155.08 | (+0.163, -2.915, +0.199) | dx +3.78, dy -0.46, dyaw -15.00 deg | 3060 | 193 / 541 mm |
| 70 | +157.48 | (-0.197, -2.875, +0.199) | dx +3.42, dy -0.42, dyaw -12.60 deg | 3620 | 186 / 524 mm |
| 74 | +159.08 | (-0.557, -2.835, +0.199) | dx +3.06, dy -0.38, dyaw -11.00 deg | 3576 | 173 / 492 mm |
| 99 | +170.08 | (-3.617, -2.455, +0.199) | dx -0.00, dy -0.00, dyaw -0.00 deg | 1554 | 0 / 0 mm |

## Detection and geometry

| step | condition | points | rings | per-ring | height [m] | range [m] | azimuth span [deg] | off-beam | detected | score | centre err [m] |
|---:|---|---:|---:|---|---:|---|---:|---:|:-:|---:|---:|
| 66 | `real` | 1463 | 7 | [4, 136, 178, 221, 289, 313, 322] | 0.90 | 2.59-4.53 | 67.6 | 0.992 | yes | 0.685 | 0.46 |
| 66 | `removed` | 0 | 0 | - | - | - | - | - | yes | 0.3854 | 0.62 |
| 66 | `raycast` | 2271 | 8 | [137, 155, 174, 292, 341, 377, 396, 399] | 0.89 | 2.44-4.11 | 79.6 | 0.000 | yes | 0.6503 | 0.11 |
| 66 | `legacy_additive` | 1463 | 9 | [87, 75, 71, 96, 209, 135, 140, 145, 505] | 1.60 | 2.44-4.95 | 81.2 | 0.995 | yes | 0.7759 | 0.19 |
| 70 | `real` | 1472 | 7 | [30, 141, 194, 216, 280, 310, 301] | 1.10 | 2.73-4.96 | 64.8 | 1.000 | yes | 0.7067 | 0.62 |
| 70 | `removed` | 0 | 0 | - | - | - | - | - | yes | 0.4022 | 0.38 |
| 70 | `raycast` | 2189 | 9 | [16, 135, 152, 189, 299, 333, 348, 364, 353] | 1.08 | 2.54-5.04 | 73.2 | 0.000 | yes | 0.6534 | 0.21 |
| 70 | `legacy_additive` | 1472 | 9 | [95, 79, 80, 155, 187, 136, 141, 149, 450] | 1.60 | 2.54-5.28 | 75.2 | 0.992 | yes | 0.7619 | 0.22 |
| 74 | `real` | 1475 | 7 | [84, 146, 195, 207, 269, 278, 296] | 1.20 | 2.91-5.36 | 61.0 | 1.000 | yes | 0.7171 | 0.49 |
| 74 | `removed` | 0 | 0 | - | - | - | - | - | NO | 0.2477 | 0.94 |
| 74 | `raycast` | 2162 | 9 | [74, 133, 152, 223, 298, 312, 322, 322, 326] | 1.23 | 2.64-4.79 | 66.4 | 0.000 | yes | 0.6736 | 0.09 |
| 74 | `legacy_additive` | 1475 | 9 | [103, 77, 90, 201, 184, 131, 151, 139, 399] | 1.60 | 2.63-5.59 | 68.6 | 0.993 | yes | 0.7271 | 0.12 |
| 99 | `real` | 953 | 8 | [60, 99, 111, 140, 152, 141, 131, 119] | 1.27 | 4.31-8.20 | 30.6 | 1.000 | yes | 0.6743 | 0.55 |
| 99 | `removed` | 0 | 0 | - | - | - | - | - | NO | no box | - |
| 99 | `raycast` | 1176 | 9 | [96, 115, 151, 177, 176, 172, 139, 91, 59] | 1.40 | 4.06-7.43 | 36.2 | 0.000 | yes | 0.5966 | 0.24 |
| 99 | `legacy_additive` | 953 | 10 | [58, 84, 193, 128, 134, 123, 98, 61, 48, 26] | 1.60 | 4.08-8.27 | 36.1 | 0.992 | yes | 0.7095 | 0.05 |

`off-beam` is the fraction of points that do not sit on a nominal beam elevation. It reads 1.000 for `real` and `legacy_additive` for different reasons. The ray cast fires the grid, so its returns are on beams by construction (0.000). The **recorded** points are on beams too, but this frame measures elevation from `base_link` xyz rather than from the cloud's own `elevation` field, and the rig's 0.86 deg pitch costs about 0.16 deg -- more than the 0.01 deg tolerance. Their 1.000 is that reconstruction, not a property of the sensor; `avsec_user_attacks.real_vs_phantom` measures the same points from the recorded polar fields and gets 0.000. `legacy_additive`'s 1.000 is real: surface sampling puts points at arbitrary elevations.

`legacy_additive` returns a cloud 1.60 m tall at every pose -- the mesh's full height, far side and underside included -- while the real vehicle and the ray cast return 0.89-1.40 m, which is what a sensor that only sees the near surface can report.

