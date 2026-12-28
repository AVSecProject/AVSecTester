import unittest
import numpy as np
from eagleye_carla_adapter.spatial_reference import (
    CausalTilt,
    SpatialReference,
    tilt_matrix,
    exp_rotation,
    quaternion_matrix,
)
from scipy.spatial.transform import Rotation


class GeometryContract(unittest.TestCase):
    def test_full_3d_rigid_body_geometry(self):
        rng = np.random.default_rng(17)
        for _ in range(200):
            roll, pitch, yaw = rng.uniform([-0.12, -0.06, -3.14], [0.12, 0.06, 3.14])
            speed = rng.uniform(3.5, 10)
            w = rng.uniform(-0.1, 0.1, 3)
            lever = np.array([0.797, 0.00355, 1.8015])
            R = Rotation.from_euler("xyz", [roll, pitch, yaw]).as_matrix()
            base = rng.normal(size=3)
            antenna = base + R @ lever
            velocity = R @ (np.array([speed, 0, 0]) + np.cross(w, lever))
            model = SpatialReference(*lever)
            out = model.update(1000000000, antenna, velocity, speed, w, roll, pitch)
            self.assertIsNotNone(out)
            np.testing.assert_allclose(out["position"][:2], base[:2], atol=1e-12)
            self.assertEqual(out["position"][2], antenna[2])
            np.testing.assert_allclose(
                out["velocity"][:2], (R @ np.array([speed, 0, 0]))[:2], atol=1e-12
            )
            self.assertEqual(out["velocity"][2], velocity[2])

    def test_flat_stationary_lever_limit_and_position_translation(self):
        a = SpatialReference(0.8, 0, 1.8)
        b = SpatialReference(0.8, 0, 1.8)
        x = a.update(10**9, [5, 2, 3], [4, 0, 0], 4, [0, 0, 0], 0, 0)
        y = b.update(10**9, [5.2, 3, 3], [4, 0, 0], 4, [0, 0, 0], 0, 0)
        np.testing.assert_allclose(x["position"], [4.2, 2, 3])
        np.testing.assert_allclose(y["position"] - x["position"], [0.2, 1, 0])
        np.testing.assert_array_equal(x["velocity"], y["velocity"])
        self.assertEqual(x["yaw"], y["yaw"])

    def test_tilt_anchor_discards_ndt_yaw_and_is_one_time(self):
        models = []
        for yaw in [-2.0, 0.0, 2.0]:
            m = CausalTilt()
            m.add(10**9, [0, 0, 0])
            m.add(1050000000, [0.01, 0.02, 0.03])
            self.assertTrue(
                m.initialize(
                    10**9, Rotation.from_euler("xyz", [0.03, -0.01, yaw]).as_quat()
                )
            )
            self.assertFalse(m.initialize(1050000000, [0, 0, 0, 1]))
            models.append(m)
        for m in models:
            np.testing.assert_allclose(
                m.rotation,
                tilt_matrix(0.03, -0.01)
                @ exp_rotation(np.array([0.01, 0.02, 0.03]) * 0.05),
                atol=1e-14,
            )
        self.assertEqual(models[0].anchor_stamp, 10**9)
        self.assertIsNone(models[0].at(1100000000))

    def test_no_future_anchor_duplicate_or_long_gap(self):
        m = CausalTilt()
        m.add(10**9, [0, 0, 0])
        self.assertFalse(m.initialize(1050000000, [0, 0, 0, 1]))
        m.initialize(10**9, [0, 0, 0, 1])
        self.assertFalse(m.add(10**9, [1, 0, 0]))
        np.testing.assert_array_equal(m.rotation, np.eye(3))
        with self.assertRaises(ValueError):
            m.add(2000000000, [0, 0, 0])
        with self.assertRaises(ValueError):
            quaternion_matrix([0, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
