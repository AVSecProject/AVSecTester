# Injection method comparison (offline, recorded frame)

- frame: `results/_smoke_inject_dense/runs/segment-00000/seed-0/clean :: /sensing/lidar/concatenated/pointcloud :: step 70`
- background points: **26459**, duplicate `(channel, azimuth_bin)` cells: **0**
- mesh: `real_car_painted.ply`, pose: lateral 0.0 m, yaw 180.0 deg, sensor height 1.6 m
- beam grid: 16 channels, 10 to -20 deg, 1800 azimuth bins (0.2 deg), range 100 m
- spoofable window: 90.0 deg centred at 0.0 deg

| distance | method | injected pts | background removed | total pts | dup (ch,az) cells | off-beam % |
|---|---|---|---|---|---|---|
| 10 m | `legacy_additive` | 400 | 0 | 26859 | 174 | 99.0 % |
| 10 m | `raycast` | 254 | 253 | 26460 | 0 | 0.0 % |
| 25 m | `legacy_additive` | 400 | 0 | 26859 | 55 | 98.5 % |
| 25 m | `raycast` | 19 | 18 | 26460 | 0 | 0.0 % |

`off-beam %` is the share of injected points whose elevation is not within 0.01 deg of one of the 16 real beam angles.
