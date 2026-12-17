# Real recorded vehicle vs. ray-cast phantom vs. legacy_additive, same pose

Source: `results/_smoke_inject_dense/runs/segment-00000/seed-0/clean::/sensing/lidar/concatenated/pointcloud::step 99`  
Recovered pose: base_link yaw `+170.080` deg, translation `(-3.6172, -2.4551, 0.1988)` m  
Recovery fit: all 951 npz points matched 951 distinct recorded points, mean residual 0.041 mm  
Mesh aligned to the real vehicle's bounding box: offset `(0.9809, 0.2644, 0.0)` m in the object frame  
The topic is named `concatenated` but the rig carries exactly one LiDAR (`lidar_top`), so it is a one-input passthrough.

| quantity | real recorded vehicle | ray-cast phantom | legacy_additive |
|---|---|---|---|
| points | 951 | 1194 | 951 |
| rings hit | 8 | 9 | 10 |
| range min [m] | 4.31 | 4.05 | 4.07 |
| range median [m] | 5.17 | 4.87 | 6.05 |
| range max [m] | 8.13 | 7.42 | 8.27 |
| azimuth span [deg] | 30.8 | 36.2 | 36.2 |
| points per ring per azimuth deg | 3.86 | 3.66 | 2.62 |
| fired cells that returned | 0.772 | 0.733 | 0.525 |
| off-beam fraction | 0.000 | 0.000 | 0.992 |
| bounding box [m] | 1.75 x 4.55 x 1.27 | 2.42 x 3.92 x 1.55 | 2.41 x 4.28 x 1.62 |
| ring ids | [8, 9, 10, 11, 12, 13, 14, 15] | [7, 8, 9, 10, 11, 12, 13, 14, 15] | [6, 7, 8, 9, 10, 11, 12, 13, 14, 15] |
| points per ring | [60, 98, 111, 140, 152, 140, 131, 119] | [92, 111, 151, 178, 178, 172, 150, 98, 64] | [26, 98, 158, 145, 142, 124, 110, 66, 49, 33] |
| measured from | recorded sensor fields | reconstructed xyz | reconstructed xyz |

