import math
import random
import unittest

from eagleye_carla_adapter.geodesy import A, F, LocalCartesian, geodetic_to_ecef, ecef_to_geodetic
from eagleye_carla_adapter.synchronizer import ExactStampPairs
from eagleye_carla_adapter.kinematics import antenna_velocity_map


class GeodesyTests(unittest.TestCase):
    def test_wgs84_axes(self):
        for geo, xyz in [((0, 0, 0), (A, 0, 0)), ((0, 90, 10), (0, A+10, 0)),
                         ((90, 0, 0), (0, 0, A*(1-F)))]:
            for actual, expected in zip(geodetic_to_ecef(*geo), xyz):
                self.assertAlmostEqual(actual, expected, places=7)
        self.assertEqual(ecef_to_geodetic(0, 0, A*(1-F)), (90.0, 0.0, 0.0))

    def test_town_scale_roundtrip(self):
        rng = random.Random(123)
        for origin in (LocalCartesian(), LocalCartesian(35, 139, 40), LocalCartesian(-40, -175, 0)):
            for _ in range(100):
                point = tuple(rng.uniform(-1000, 1000) for _ in range(3))
                result = origin.to_map(*origin.to_geodetic(*point))
                for actual, expected in zip(result, point):
                    self.assertAlmostEqual(actual, expected, places=6)

    def test_velocity_frame_and_covariance(self):
        origin = LocalCartesian()
        self.assertEqual(origin.velocity_to_ecef((1, 2, 3)), (3.0, 1.0, 2.0))
        cov = (1, 0, 0, 0, 4, 0, 0, 0, 9)
        self.assertEqual(origin.position_covariance_to_enu(cov, 0, 0), cov)
        rotated = origin.position_covariance_to_enu(cov, 35, 139)
        self.assertAlmostEqual(rotated[0]+rotated[4]+rotated[8], 14)
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(rotated[3*i+j], rotated[3*j+i])

    def test_invalid_values(self):
        with self.assertRaises(ValueError):
            LocalCartesian(91, 0, 0)
        with self.assertRaises(ValueError):
            LocalCartesian().to_geodetic(math.nan, 0, 0)
        with self.assertRaises(ValueError):
            ecef_to_geodetic(0, 0, 0)


class PairTests(unittest.TestCase):
    def test_exact_stamp_and_either_arrival_order(self):
        pairs = ExactStampPairs()
        self.assertIsNone(pairs.add('position', 100, 'p'))
        self.assertIsNone(pairs.add('velocity', 101, 'wrong'))
        self.assertEqual(pairs.add('velocity', 100, 'v'), ('p', 'v'))
        self.assertEqual(pairs.add('position', 101, 'p1'), ('p1', 'wrong'))
        self.assertIsNone(pairs.add('velocity', 100, 'old'))
        self.assertIsNone(pairs.add('position', 100, 'old'))

    def test_missing_stream_is_bounded(self):
        pairs = ExactStampPairs(2)
        for stamp in range(1, 11):
            self.assertIsNone(pairs.add('position', stamp, stamp))
        self.assertEqual(len(pairs.positions), 2)
        self.assertEqual(pairs.evicted, 8)
        self.assertEqual(pairs.add('velocity', 10, 'v'), (10, 'v'))
        self.assertEqual(len(pairs.positions), 0)


class KinematicsTests(unittest.TestCase):
    def test_translation_and_carla_map_handedness(self):
        self.assertEqual(antenna_velocity_map((4,2,1),(0,0,0),(1,2,3)), (4.0,-2.0,1.0))

    def test_rotating_antenna(self):
        result=antenna_velocity_map((0,0,0),(0,0,90),(2,0,0))
        self.assertAlmostEqual(result[0],0)
        self.assertAlmostEqual(result[1],-math.pi)
        self.assertAlmostEqual(result[2],0)

    def test_nonfinite_observation_rejected(self):
        with self.assertRaises(ValueError):
            antenna_velocity_map((math.nan,0,0),(0,0,0),(0,0,0))


if __name__ == '__main__':
    unittest.main()
