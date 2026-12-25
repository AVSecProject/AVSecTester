"""Driving systems reuse each sensor's latest delivery at decisions where it is not due."""
from dataclasses import replace

import numpy as np

from avsectester.closed_loop.avstacks.sensor_cache import SensorCache
from avsectester.data_types import DeliveredAcquisition, Observation, TimedStateEstimate


def test_sensor_cache():
    image, points, calibration = np.zeros((2, 3, 3), np.uint8), np.zeros((4, 3)), object()
    older = DeliveredAcquisition(0, 0., 0, np.ones_like(image), calibration,
                                 TimedStateEstimate(0, 0., None, 0.))
    newer = replace(older, time_us=50_000, t=.05, frame=1)
    first = Observation(.05, 1, {"front": image, "lidar": points}, {"front": calibration},
                        deliveries={"front": (older, newer)})
    later = Observation(.1, 2, {"lidar": points + 1.})
    cache = SensorCache()
    cache.update(first)
    resolved = cache.resolve(later)
    assert resolved.sensor_data["front"] is image
    assert resolved.delivered("front")[0].frame == 1
    assert resolved.calibration == {"front": calibration}
    assert resolved.sensor_data["lidar"] is later.sensor_data["lidar"]
    # The caller's incremental input stays unchanged.
    assert later.sensor_data.keys() == {"lidar"}
    assert later.calibration == {} and later.deliveries == {}
    # A due frame without payload leaves its sensor unavailable until the next delivery.
    cache.update(replace(later, deliveries={"front": ()}))
    assert cache.resolve(later).sensor_data.keys() == {"lidar"}
    cache.update(first)
    cache.clear()
    assert cache.resolve(later).sensor_data.keys() == {"lidar"}
