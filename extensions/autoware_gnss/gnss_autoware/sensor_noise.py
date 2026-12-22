"""Receiver noise for the CARLA Autoware GNSS observation."""

__all__ = ['GnssPositionNoise']
from copy import deepcopy
from dataclasses import replace
import math

import numpy as np


class GnssPositionNoise:
    """Perturb map-frame GNSS position and report its added horizontal covariance."""

    def __init__(self, horizontal_axis_stddev_m: float):
        if not math.isfinite(horizontal_axis_stddev_m) or horizontal_axis_stddev_m <= 0:
            raise ValueError("horizontal_axis_stddev_m must be finite and positive")
        self.stddev_m = horizontal_axis_stddev_m

    def transform(self, message, context):
        if (
            message.type != "geometry_msgs/msg/PoseWithCovarianceStamped"
            or message.fields["header"]["frame_id"] != "map"
        ):
            raise ValueError("Expected a map-frame GNSS PoseWithCovarianceStamped")

        fields = deepcopy(message.fields)
        observation = fields["pose"]
        position = observation["pose"]["position"]
        noise_m = context.rng.normal(0.0, self.stddev_m, size=2)
        position["x"] += float(noise_m[0])
        position["y"] += float(noise_m[1])

        covariance = np.array(observation["covariance"], dtype=float, copy=True).reshape(6, 6)
        variance_m2 = self.stddev_m**2
        covariance[0, 0] += variance_m2
        covariance[1, 1] += variance_m2
        observation["covariance"] = covariance.reshape(36)
        return replace(message, fields=fields)
