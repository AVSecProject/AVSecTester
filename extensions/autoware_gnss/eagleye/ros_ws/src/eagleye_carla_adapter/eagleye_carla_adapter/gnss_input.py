"""Forwarded GNSS position + independent map velocity -> Eagleye RtklibNav.

No velocity is fabricated, derived from attacked positions, or read from EKF.
Inputs must carry exactly matching sensor timestamps and use the map frame.
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseWithCovarianceStamped, TwistStamped
from sensor_msgs.msg import NavSatFix, NavSatStatus
from rtklib_msgs.msg import RtklibNav

from .geodesy import LocalCartesian, geodetic_to_ecef
from .synchronizer import ExactStampPairs


class GnssInput(Node):
    def __init__(self):
        super().__init__("eagleye_carla_gnss_input")
        def parameter(name, default):
            return self.declare_parameter(name, default).value
        self.origin = LocalCartesian(parameter("origin_latitude", 0.0),
                                     parameter("origin_longitude", 0.0),
                                     parameter("origin_altitude", 0.0))
        self.map_frame = parameter("map_frame", "map")
        self.gnss_frame = parameter("gnss_frame", "gnss_link")
        self.pairs = ExactStampPairs(parameter("pending_capacity", 64))
        self.received = {"position": 0, "velocity": 0}
        self.published = 0
        self.rejected = 0
        self.fix_pub = self.create_publisher(NavSatFix, "/eagleye_adapter/fix", 10)
        self.nav_pub = self.create_publisher(RtklibNav, "/eagleye_adapter/rtklib_nav", 10)
        self.position_sub = self.create_subscription(
            PoseWithCovarianceStamped, "/sensing/gnss/pose_with_covariance",
            lambda msg: self.ingest("position", msg), qos_profile_sensor_data)
        self.velocity_sub = self.create_subscription(
            TwistStamped, "/eagleye_adapter/independent_velocity_map",
            lambda msg: self.ingest("velocity", msg), qos_profile_sensor_data)
        self.create_timer(5.0, self.report)
        self.get_logger().info(
            f"Synthetic WGS84 local Cartesian origin={self.origin}; "
            "requires independent map velocity at exactly matching sensor stamps. "
            "This node enables no velocity provider.")

    def report(self):
        self.get_logger().info(
            f"received={self.received} published={self.published} "
            f"rejected={self.rejected} unmatched_evicted={self.pairs.evicted}")

    def ingest(self, kind, msg):
        self.received[kind] += 1
        if msg.header.frame_id != self.map_frame:
            self.rejected += 1
            self.get_logger().error(f"Rejected {kind} frame {msg.header.frame_id!r}; expected {self.map_frame!r}")
            return
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if stamp <= 0:
            self.rejected += 1
            return
        pair = self.pairs.add(kind, stamp, msg)
        if pair is not None:
            try:
                self.publish_pair(*pair)
            except ValueError as error:
                self.rejected += 1
                self.get_logger().error(f"Rejected pair: {error}")

    def publish_pair(self, position, velocity):
        point = position.pose.pose.position
        lat, lon, height = self.origin.to_geodetic(point.x, point.y, point.z)
        covariance = np.asarray(position.pose.covariance, dtype=float).reshape(6, 6)[:3, :3]
        if (not np.isfinite(covariance).all()
                or not np.allclose(covariance, covariance.T, rtol=0, atol=1e-10)
                or np.linalg.eigvalsh(covariance).min() < -1e-10):
            raise ValueError("Position covariance must be finite, symmetric and positive semidefinite")
        linear = velocity.twist.linear
        ecef_velocity = self.origin.velocity_to_ecef((linear.x, linear.y, linear.z))
        fix = NavSatFix()
        fix.header.stamp = position.header.stamp
        fix.header.frame_id = self.gnss_frame
        fix.status.status = NavSatStatus.STATUS_FIX
        fix.status.service = NavSatStatus.SERVICE_GPS
        fix.latitude, fix.longitude, fix.altitude = lat, lon, height
        fix.position_covariance = self.origin.position_covariance_to_enu(covariance.ravel(), lat, lon)
        fix.position_covariance_type = NavSatFix.COVARIANCE_TYPE_KNOWN
        nav = RtklibNav()
        nav.header = fix.header
        nav.status = fix
        nav.ecef_pos.x, nav.ecef_pos.y, nav.ecef_pos.z = geodetic_to_ecef(lat, lon, height)
        nav.ecef_vel.x, nav.ecef_vel.y, nav.ecef_vel.z = ecef_velocity
        # Match native type=3 converter's simulation-time millisecond convention.
        nav.tow = fix.header.stamp.sec * 1000 + fix.header.stamp.nanosec // 1_000_000
        self.fix_pub.publish(fix)
        self.nav_pub.publish(nav)
        self.published += 1


def main():
    rclpy.init()
    node = GnssInput()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
