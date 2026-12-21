import pytest

from avsectester.closed_loop.simulators.messages import require_absolute_topic


def test_absolute_topic_name():
    require_absolute_topic("/carla/_ego/imu_42")
    for invalid in ("scan", "/imu-raw"):
        with pytest.raises(ValueError, match="absolute ROS topic name"):
            require_absolute_topic(invalid)
