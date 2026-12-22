"""Opt-in estimated-attitude output-point adapter with a bounded startup guard.

Raw native poses remain on a separate public topic. No truth attitude, Kalman
gain tuning, native diagnostic impersonation, or estimator code patch is used.
"""
from collections import deque
import copy
import json

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from tf2_ros import Buffer, TransformListener, TransformException
from geometry_msgs.msg import PoseWithCovarianceStamped
from std_msgs.msg import String

from .pose_reference import antenna_to_base, StartupPoseGuard
from .covariance_scaling import scale_planar_covariance


class PoseReference(Node):
    def __init__(self):
        super().__init__('eagleye_pose_reference_adapter')
        self.guard=StartupPoseGuard(window_s=self.declare_parameter('startup_window_s',5.0).value)
        self.convert=self.declare_parameter('convert_reference_point',True).value
        self.covariance_scale=float(self.declare_parameter('horizontal_covariance_scale',1.0).value)
        scale_planar_covariance([1.0 if i%7==0 else 0.0 for i in range(36)],self.covariance_scale)
        self.base_frame=self.declare_parameter('base_frame','base_link').value
        self.gnss_frame=self.declare_parameter('gnss_frame','gnss_link').value
        self.tf=Buffer();self.listener=TransformListener(self.tf,self)
        self.gnss=deque(maxlen=128)
        self.lever=None;self.received=self.forwarded=self.quarantined=0
        self.pub=self.create_publisher(PoseWithCovarianceStamped,
            '/localization/pose_estimator/eagleye/pose_with_covariance/to_relay',20)
        self.events=self.create_publisher(String,'/eagleye_adapter/pose_reference_status',20)
        self.create_subscription(PoseWithCovarianceStamped,'/sensing/gnss/pose_with_covariance',self.on_gnss,qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped,'/eagleye_adapter/pose_antenna_raw',self.on_pose,50)

    def on_gnss(self,message):
        if message.header.frame_id!='map':return
        p=message.pose.pose.position
        self.gnss.append((message.header.stamp.sec+message.header.stamp.nanosec*1e-9,[p.x,p.y,p.z]))

    def record(self,stamp,action,reason):
        record=dict(source_stamp_s=stamp,action=action,reason=reason,
                    startup_guard_expired=self.guard.expired,first_pose_stamp_s=self.guard.first,
                    convert_reference_point=self.convert,lever_base_xyz_m=self.lever,
                    received=self.received,forwarded=self.forwarded,quarantined=self.quarantined)
        message=String();message.data=json.dumps(record,allow_nan=False);self.events.publish(message)
        if action!='forward':self.get_logger().warning(message.data)

    def on_pose(self,message):
        self.received+=1
        stamp=message.header.stamp.sec+message.header.stamp.nanosec*1e-9
        p=message.pose.pose.position;q=message.pose.pose.orientation
        reference=next(((t,v) for t,v in reversed(self.gnss) if t<=stamp),None)
        if message.header.frame_id!='map':
            self.quarantined+=1;self.record(stamp,'reject','invalid_frame');return
        accepted,reason=self.guard.accept(stamp,[p.x,p.y,p.z],*(reference or (None,None)))
        if not accepted:
            self.quarantined+=1;self.record(stamp,'quarantine',reason);return
        try:
            if self.lever is None:
                transform=self.tf.lookup_transform(self.base_frame,self.gnss_frame,Time())
                t=transform.transform.translation;self.lever=[t.x,t.y,t.z]
            position,covariance=antenna_to_base([p.x,p.y,p.z],[q.x,q.y,q.z,q.w],
                message.pose.covariance,self.lever if self.convert else [0,0,0])
        except (ValueError,TransformException) as error:
            self.quarantined+=1;self.record(stamp,'reject',str(error));return
        output=copy.deepcopy(message)
        output.pose.pose.position.x,output.pose.pose.position.y,output.pose.pose.position.z=map(float,position)
        output.pose.covariance=list(map(float,scale_planar_covariance(covariance,self.covariance_scale).ravel()))
        self.pub.publish(output);self.forwarded+=1;self.record(stamp,'forward',reason)


def main():
    rclpy.init();node=PoseReference()
    try:rclpy.spin(node)
    finally:node.destroy_node();rclpy.try_shutdown()


if __name__=='__main__':main()
