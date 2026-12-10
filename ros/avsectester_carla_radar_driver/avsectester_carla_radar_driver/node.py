"""Publish one radar track array per CARLA radar frame."""

from dataclasses import asdict
from uuid import NAMESPACE_OID, uuid5

from radar_msgs.msg import RadarTrack, RadarTracks
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2

from .conversion import ClusterParameters, Target, cluster_points, parse_points


def _track(target: Target, sec: int, nanosec: int, index: int) -> RadarTrack:
    result = RadarTrack()
    identifier = f"avsectester_carla_radar_driver:{sec}:{nanosec}:{index}"
    result.uuid.uuid = list(uuid5(NAMESPACE_OID, identifier).bytes)
    for name in ("position", "velocity", "size"):
        destination = getattr(result, name)
        destination.x, destination.y, destination.z = getattr(target, name)
    result.classification = target.classification
    result.position_covariance = list(target.position_covariance)
    result.velocity_covariance = list(target.velocity_covariance)
    result.acceleration_covariance = list(target.acceleration_covariance)
    result.size_covariance = list(target.size_covariance)
    return result


class CarlaRadarDriver(Node):
    """Convert each CARLA radar cloud into one radar track array.

    CARLA publishes a fixed point layout, so a cloud that cannot be decoded stops the node.
    """

    def __init__(self) -> None:
        super().__init__("carla_radar_driver")
        defaults = asdict(ClusterParameters())
        parameters = self.declare_parameters("", [
            (name, list(value) if isinstance(value, tuple) else value)
            for name, value in defaults.items()
        ])
        self._clustering = ClusterParameters(
            **{parameter.name: parameter.value for parameter in parameters}
        )
        self._invalid_points = 0
        self._publisher = self.create_publisher(RadarTracks, "output/tracks", 1)
        self._subscription = self.create_subscription(
            PointCloud2, "input/pointcloud", self._publish_tracks,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )

    def _publish_tracks(self, cloud: PointCloud2) -> None:
        try:
            targets, invalid = cluster_points(parse_points(cloud), self._clustering)
        except ValueError as error:
            self.get_logger().fatal(f"Invalid CARLA radar cloud: {error}")
            raise RuntimeError(f"Invalid CARLA radar cloud: {error}") from error
        if invalid:
            self._invalid_points += invalid
            self.get_logger().warning(
                f"Discarded {self._invalid_points} non-finite radar points so far",
                throttle_duration_sec=5.0,
            )
        message = RadarTracks()
        message.header = cloud.header
        stamp = cloud.header.stamp
        message.tracks = [
            _track(target, stamp.sec, stamp.nanosec, index)
            for index, target in enumerate(targets)
        ]
        self._publisher.publish(message)


def main() -> None:
    rclpy.init()
    node = CarlaRadarDriver()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
