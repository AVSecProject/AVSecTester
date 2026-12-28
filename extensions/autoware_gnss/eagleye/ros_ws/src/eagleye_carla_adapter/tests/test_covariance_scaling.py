"""Position covariance changes must preserve PSD and unaffected attitude entries."""
import unittest

import numpy as np

from eagleye_carla_adapter.covariance_scaling import scale_planar_covariance


class CovarianceScalingContract(unittest.TestCase):
    def test_correlated_covariance_remains_psd_without_mutating_input(self):
        matrix = np.random.default_rng(8).normal(size=(6, 6))
        covariance = matrix @ matrix.T
        original = covariance.copy()
        scaled = scale_planar_covariance(covariance, 0.0026682475782145248)
        np.testing.assert_array_equal(covariance, original)
        np.testing.assert_array_equal(scaled[2:, 2:], covariance[2:, 2:])
        self.assertGreaterEqual(np.linalg.eigvalsh(scaled).min(), -1e-12)
        self.assertLess(scaled[0, 0], covariance[0, 0])
        self.assertNotEqual(scaled[0, 5], covariance[0, 5])

    def test_invalid_scale_is_not_silently_clamped(self):
        for factor in [0, -1, float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                scale_planar_covariance(np.eye(6), factor)
