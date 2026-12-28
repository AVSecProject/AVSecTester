"""Opt-in horizontal virtual GNSS input for a hosted AVSecTester experiment."""
import copy
from collections import OrderedDict

import rclpy
from geometry_msgs.msg import TransformStamped, TwistWithCovarianceStamped
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Imu
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformException, TransformListener

from .gnss_input import GnssInput
from .spatial_reference import SpatialReference, CausalTilt
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
import json


def xyz(vector):
    return vector.x, vector.y, vector.z


class PlanarGnssInput(GnssInput):
    def __init__(self):
        super().__init__()
        self.pending = OrderedDict()
        self.capacity = self.get_parameter("pending_capacity").value
        self.newest_processed = -1
        self.unmatched = 0
        self.unobservable = 0
        self.missing_transform = 0
        self.model = None
        self.tilt = CausalTilt()
        self.spatial_status = self.create_publisher(String, "/eagleye_adapter/spatial_reference_status", 100)
        self.create_subscription(PoseStamped, "/localization/pose_estimator/pose", self.initialize_tilt, qos_profile_sensor_data)
        self.base_frame = "base_link"
        self.antenna_frame = "gnss_link"
        self.gnss_frame = "eagleye_virtual_gnss_link"
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.static_tf = StaticTransformBroadcaster(self)
        self.received.update(wheel=0, imu=0)
        self.create_subscription(
            TwistWithCovarianceStamped, "/sensing/vehicle_velocity_converter/twist_with_covariance",
            lambda message: self.ingest("wheel", message), qos_profile_sensor_data,
        )
        self.create_subscription(
            Imu, "/sensing/imu/imu_data",
            lambda message: self.ingest("imu", message), qos_profile_sensor_data,
        )

    def initialize_tilt(self, message):
        if message.header.frame_id != self.map_frame:
            return
        stamp = message.header.stamp.sec * 1000000000 + message.header.stamp.nanosec
        q = message.pose.orientation
        if self.tilt.initialize(stamp, [q.x, q.y, q.z, q.w]):
            self.get_logger().info("SPATIAL_TILT_INITIALIZED " + json.dumps(dict(stamp_ns=stamp, quaternion_xyzw=self.tilt.anchor_quaternion, current_stamp_ns=self.tilt.stamp)))

    def report(self):
        self.get_logger().info(
            f"planar received={self.received} published={self.published} rejected={self.rejected} "
            f"unmatched={self.unmatched} unobservable={self.unobservable} missing_tf={self.missing_transform}"
        )

    def ingest(self, kind, msg):
        self.received[kind] += 1
        expected_frame = self.map_frame if kind in ("position", "velocity") else self.base_frame
        if msg.header.frame_id != expected_frame:
            self.rejected += 1
            return
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if stamp <= 0 or stamp <= self.newest_processed:
            return
        if kind == "imu":
            self.tilt.add(stamp, xyz(msg.angular_velocity))
            angles = self.tilt.at(stamp)
            if angles is not None:
                self.get_logger().info("SPATIAL_TILT_PROPAGATED " + json.dumps(dict(stamp_ns=stamp, omega_xyz_rad_s=xyz(msg.angular_velocity), roll_pitch_rad=angles, anchor_stamp_ns=self.tilt.anchor_stamp)))
        group = self.pending.setdefault(stamp, {})
        group[kind] = msg
        if len(group) == 4:
            self.newest_processed = stamp
            self.pending.pop(stamp)
            for old in list(self.pending):
                if old < stamp:
                    self.pending.pop(old)
                    self.unmatched += 1
            self.publish_group(stamp, **group)
        if len(self.pending) > self.capacity:
            self.pending.popitem(last=False)
            self.unmatched += 1

    def initialize_reference(self):
        try:
            lever = self.tf.lookup_transform(self.base_frame, self.antenna_frame, Time()).transform.translation
        except TransformException:
            self.missing_transform += 1
            return
        self.model = SpatialReference(lever.x, lever.y, lever.z)
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id = self.base_frame
        tf.child_frame_id = self.gnss_frame
        tf.transform.translation.z = lever.z
        tf.transform.rotation.w = 1.0
        self.static_tf.sendTransform(tf)
        self.get_logger().info(f"planar input reference lever_base_xyz_m={xyz(lever)}")

    def publish_group(self, stamp, position, velocity, wheel, imu):
        if self.model is None:
            self.initialize_reference()
            if self.model is None:
                return
        try:
            angles = self.tilt.at(stamp)
            if angles is None:
                self.unobservable += 1
                return
            virtual = self.model.update(
                stamp, xyz(position.pose.pose.position), xyz(velocity.twist.linear),
                wheel.twist.twist.linear.x, xyz(imu.angular_velocity), *angles,
            )
            if virtual is None:
                self.unobservable += 1
                return
            shifted_position = copy.deepcopy(position)
            shifted_velocity = copy.deepcopy(velocity)
            point = shifted_position.pose.pose.position
            vector = shifted_velocity.twist.linear
            point.x, point.y, point.z = map(float, virtual["position"])
            vector.x, vector.y, vector.z = map(float, virtual["velocity"])
            self.publish_pair(shifted_position, shifted_velocity)
            evidence = dict(virtual, anchor_stamp_ns=self.tilt.anchor_stamp, anchor_quaternion_xyzw=self.tilt.anchor_quaternion, tilt_stamp_ns=stamp, tilt_propagation_steps=self.tilt.steps, lever_base_xyz_m=self.model.lever.tolist(), uses_ndt_position=False, uses_ndt_yaw=False, continuing_ndt_attitude_feedback=False)
            evidence["position"] = evidence["position"].tolist()
            evidence["velocity"] = evidence["velocity"].tolist()
            status = String()
            status.data = json.dumps(evidence)
            self.spatial_status.publish(status)
        except ValueError as error:
            self.rejected += 1
            self.get_logger().error(f"planar input rejected stamp={stamp}: {error}")


def main():
    rclpy.init()
    node = PlanarGnssInput()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
