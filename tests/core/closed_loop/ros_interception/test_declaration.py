"""ROS stages, forwarding and observation declarations."""

import math

import pytest

from avsectester.closed_loop.ros_interception.declaration import (
    InterceptedTopic, InterceptionDeclaration, PoseNoise, PoseProjection,
)
from avsectester.closed_loop.simulators.messages import MessageStage


def test_interception_declaration():
    pose = InterceptedTopic("/pose", "nav_msgs/msg/Odometry", ("/ekf",), "gnss")
    companion = InterceptedTopic("/companion", "geometry_msgs/msg/Pose", ("/carla",), passthrough=True)
    projection = PoseProjection(pose.name, "/ekf", "map", "base_link")
    declaration = InterceptionDeclaration(
        (pose, companion), projection, observed_topics=(companion.name, "/clock"),
        observed_sensors=((companion.name, "gnss"),))
    assert declaration.stages == {
        "/pose": MessageStage(sensor="gnss"),
        "/clock": MessageStage(modifiable=False),
        "/companion": MessageStage(sensor="gnss", modifiable=False),
    }
    forwarding, observation = declaration.relay_configurations(startup_timeout_s=2.)
    assert forwarding["role"] == "forwarding" and observation["role"] == "observation"
    assert [item["name"] for item in forwarding["topics"]] == [pose.name, companion.name]
    assert forwarding["topics"][1]["passthrough"] is True
    assert forwarding["observed_topics"] == [] and forwarding["projection"]["pose_topic"] == pose.name
    assert observation["topics"] == [] and observation["projection"] is None
    assert observation["observed_topics"] == [companion.name, "/clock"]
    assert forwarding["startup_timeout_s"] == observation["startup_timeout_s"] == 2.
    assert InterceptionDeclaration((companion,)).stages == {}
    with pytest.raises(ValueError, match="cannot be both modified and observed: /pose"):
        InterceptionDeclaration((pose,), observed_topics=(pose.name,))


def test_pose_noise():
    noise = PoseNoise(.1, angle_std_deg=180.)
    topic = InterceptedTopic("/gnss", "geometry_msgs/msg/PoseWithCovarianceStamped", ("/carla",), noise=noise)
    forwarding, = InterceptionDeclaration((topic,)).relay_configurations(startup_timeout_s=2.)
    assert PoseNoise(**forwarding["topics"][0]["noise"]) == noise
    assert noise.covariance[::7] == pytest.approx([.01] * 3 + [math.pi ** 2] * 3)
    assert sum(noise.covariance) == pytest.approx(sum(noise.covariance[::7]))
    with pytest.raises(ValueError, match="pose noise requires type"):
        InterceptedTopic("/odometry", "nav_msgs/msg/Odometry", ("/ekf",), noise=noise)
