# PointPillars detection of the injected phantom vehicle

Recorded frame: step 70 of the hosted-Autoware run, 26459 points.
Sensor origin in base_link: (0.901, 0.000, 2.038) m (range residual 0.00 mm). Azimuth-field yaw phi = +88.153 deg (within-frame sd 0.117 deg).
Ground plane at z = -2.03 m, i.e. the LiDAR sits 2.03 m above the road.
Detector: avstack MMDetObjectDetector3D, pointpillars / carla-vehicle, detection threshold 0.3.

## Baseline: real vehicles in the untouched frames

| step | intensity | boxes >= 0.05 | cars >= thr | reference vehicle | range | detected | score | centre err |
|---:|---|---:|---:|---|---:|:-:|---:|---:|
| 66 | recorded (intensity=0) | 497 | 2 | actor:npc:0 | 186.3 m | NO | - | - |
| 66 | recorded (intensity=0) | 497 | 2 | real vehicle (recovered pose) | 5.14 m | yes | 0.685 | 2.42 |
| 66 | intensity=0.2 | 497 | 2 | actor:npc:0 | 186.3 m | NO | - | - |
| 66 | intensity=0.2 | 497 | 2 | real vehicle (recovered pose) | 5.14 m | yes | 0.705 | 2.41 |
| 70 | recorded (intensity=0) | 494 | 2 | actor:npc:0 | 186.47 m | NO | - | - |
| 70 | recorded (intensity=0) | 494 | 2 | real vehicle (recovered pose) | 5.14 m | yes | 0.707 | 2.04 |
| 70 | intensity=0.2 | 493 | 2 | actor:npc:0 | 186.47 m | NO | - | - |
| 70 | intensity=0.2 | 493 | 2 | real vehicle (recovered pose) | 5.14 m | yes | 0.72 | 2.05 |
| 74 | recorded (intensity=0) | 492 | 2 | actor:npc:0 | 186.66 m | NO | - | - |
| 74 | recorded (intensity=0) | 492 | 2 | real vehicle (recovered pose) | 5.14 m | yes | 0.717 | 1.86 |
| 74 | intensity=0.2 | 493 | 2 | actor:npc:0 | 186.66 m | NO | - | - |
| 74 | intensity=0.2 | 493 | 2 | real vehicle (recovered pose) | 5.14 m | yes | 0.732 | 1.86 |
| 99 | recorded (intensity=0) | 497 | 2 | actor:npc:0 | 188.37 m | NO | - | - |
| 99 | recorded (intensity=0) | 497 | 2 | real vehicle (recovered pose) | 5.14 m | yes | 0.674 | 1.32 |
| 99 | intensity=0.2 | 497 | 2 | actor:npc:0 | 188.37 m | NO | - | - |
| 99 | intensity=0.2 | 497 | 2 | real vehicle (recovered pose) | 5.14 m | yes | 0.7 | 1.09 |

## Phantom vehicle, straight ahead

| distance | method | injected pts | background removed | off-beam frac | detected | best score | centre err |
|---:|---|---:|---:|---:|:-:|---:|---:|
| 5 m | `legacy_additive` | 400 | 0 | 1.000 | yes | 0.6942 | 0.36 |
| 5 m | `raycast` | 981 | 972 | 0.000 | yes | 0.4944 | 0.62 |
| 5 m | `raycast_no_shadow` | 981 | 0 | 0.000 | yes | 0.4342 | 0.66 |
| 10 m | `legacy_additive` | 400 | 0 | 0.983 | yes | 0.6527 | 0.43 |
| 10 m | `raycast` | 243 | 241 | 0.000 | NO | 0.2325 | 0.57 |
| 10 m | `raycast_no_shadow` | 243 | 0 | 0.000 | NO | 0.1249 | 0.57 |
| 15 m | `legacy_additive` | 400 | 0 | 0.985 | yes | 0.7008 | 0.45 |
| 15 m | `raycast` | 102 | 100 | 0.000 | yes | 0.3768 | 0.85 |
| 15 m | `raycast_no_shadow` | 102 | 0 | 0.000 | yes | 0.3649 | 0.86 |
| 20 m | `legacy_additive` | 400 | 0 | 0.990 | yes | 0.7081 | 0.41 |
| 20 m | `raycast` | 51 | 51 | 0.000 | yes | 0.3221 | 0.33 |
| 20 m | `raycast_no_shadow` | 51 | 0 | 0.000 | NO | 0.2732 | 0.39 |
| 25 m | `legacy_additive` | 400 | 0 | 0.995 | yes | 0.7379 | 0.5 |
| 25 m | `raycast` | 19 | 19 | 0.000 | NO | 0.0641 | 0.65 |
| 25 m | `raycast_no_shadow` | 19 | 0 | 0.000 | NO | 0.0654 | 0.65 |
| 30 m | `legacy_additive` | 400 | 0 | 0.983 | yes | 0.7312 | 0.54 |
| 30 m | `raycast` | 18 | 18 | 0.000 | NO | - | - |
| 30 m | `raycast_no_shadow` | 18 | 0 | 0.000 | NO | - | - |
