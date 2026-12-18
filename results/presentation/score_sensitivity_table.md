# Sensitivity of the phantom's score to distance and yaw (frame step 70)

Decision threshold 0.3. Detector score cut 0.05, so a sub-threshold best score is reported rather than no box at all.
**Scores are comparable to each other only** -- the checkpoint was trained on a 32-channel +2.4..-17.6 deg rig at 1.6 m, this rig is 16-channel +10..-20 deg at 2.03 m.

## Distance scan (yaw 180 deg)

| distance_m | method | injected pts | rings | ring ids | cloud height [m] | top z [m] | azimuth span [deg] | detected | score |
|---:|---|---:|---:|---|---:|---:|---:|:-:|---:|
| 8.0 m | `raycast` | 444 | 6 | [7, 8, 9, 10, 11, 12] | 1.00 | -0.54 | 17.4 | yes | 0.4581 |
| 8.5 m | `raycast` | 421 | 6 | [7, 8, 9, 10, 11, 12] | 1.09 | -0.57 | 16.2 | yes | 0.4675 |
| 9.0 m | `raycast` | 325 | 5 | [7, 8, 9, 10, 11] | 0.92 | -0.61 | 15.0 | yes | 0.4254 |
| 9.5 m | `raycast` | 311 | 5 | [7, 8, 9, 10, 11] | 0.99 | -0.64 | 14.0 | yes | 0.3578 |
| 10.0 m | `raycast` | 243 | 5 | [7, 8, 9, 10, 11] | 1.20 | -0.67 | 13.0 | NO | 0.2325 |
| 10.5 m | `raycast` | 221 | 4 | [7, 8, 9, 10] | 0.82 | -0.70 | 12.4 | NO | 0.2696 |
| 11.0 m | `raycast` | 212 | 4 | [7, 8, 9, 10] | 0.87 | -0.74 | 11.6 | NO | 0.2639 |
| 11.5 m | `raycast` | 185 | 4 | [7, 8, 9, 10] | 1.03 | -0.77 | 11.0 | NO | 0.2452 |
| 12.0 m | `raycast` | 155 | 4 | [6, 7, 8, 9] | 1.00 | -0.43 | 10.6 | yes | 0.3994 |
| 12.5 m | `raycast` | 158 | 4 | [6, 7, 8, 9] | 1.06 | -0.44 | 10.0 | yes | 0.4367 |
| 13.0 m | `raycast` | 158 | 4 | [6, 7, 8, 9] | 1.11 | -0.45 | 9.6 | yes | 0.4529 |
| 13.5 m | `raycast` | 156 | 4 | [6, 7, 8, 9] | 1.17 | -0.47 | 9.2 | yes | 0.4785 |
| 14.0 m | `raycast` | 120 | 4 | [6, 7, 8, 9] | 1.33 | -0.48 | 8.8 | yes | 0.4201 |
| 14.5 m | `raycast` | 105 | 3 | [6, 7, 8] | 0.83 | -0.50 | 8.4 | yes | 0.4223 |
| 15.0 m | `raycast` | 102 | 3 | [6, 7, 8] | 0.87 | -0.52 | 8.0 | yes | 0.3768 |
| 15.5 m | `raycast` | 100 | 3 | [6, 7, 8] | 0.90 | -0.53 | 7.8 | yes | 0.3483 |
| 16.0 m | `raycast` | 98 | 3 | [6, 7, 8] | 0.94 | -0.55 | 7.4 | yes | 0.4342 |

## Yaw scan

| yaw_deg | method | injected pts | rings | ring ids | cloud height [m] | top z [m] | azimuth span [deg] | detected | score |
|---:|---|---:|---:|---|---:|---:|---:|:-:|---:|
| 170.0 deg | `raycast` | 265 | 5 | [7, 8, 9, 10, 11] | 1.22 | -0.67 | 14.6 | yes | 0.498 |
| 175.0 deg | `raycast` | 248 | 5 | [7, 8, 9, 10, 11] | 1.19 | -0.67 | 13.0 | NO | 0.2934 |
| 180.0 deg | `raycast` | 243 | 5 | [7, 8, 9, 10, 11] | 1.20 | -0.67 | 13.0 | NO | 0.2325 |
| 185.0 deg | `raycast` | 249 | 5 | [7, 8, 9, 10, 11] | 1.19 | -0.67 | 13.2 | yes | 0.4115 |
| 190.0 deg | `raycast` | 266 | 5 | [7, 8, 9, 10, 11] | 1.21 | -0.67 | 14.6 | yes | 0.5028 |
| 170.0 deg | `raycast` | 118 | 3 | [6, 7, 8] | 1.18 | -0.51 | 9.6 | yes | 0.5931 |
| 175.0 deg | `raycast` | 107 | 3 | [6, 7, 8] | 1.12 | -0.52 | 8.4 | yes | 0.448 |
| 180.0 deg | `raycast` | 102 | 3 | [6, 7, 8] | 0.87 | -0.52 | 8.0 | yes | 0.3768 |
| 185.0 deg | `raycast` | 106 | 3 | [6, 7, 8] | 0.97 | -0.52 | 8.4 | yes | 0.4132 |
| 190.0 deg | `raycast` | 117 | 3 | [6, 7, 8] | 1.15 | -0.51 | 9.6 | yes | 0.5186 |

