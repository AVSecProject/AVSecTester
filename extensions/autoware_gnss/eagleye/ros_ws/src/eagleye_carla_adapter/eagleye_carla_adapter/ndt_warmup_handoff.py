"""Opt-in one-way NDT deactivation after continuous Eagleye pose output.

Uses only the native SetBool service. It never rewrites a localization message,
resets EKF, changes uncertainty, or supplies diagnostics on behalf of a native node.
Continuity is a handoff guard, not a claim of localization quality or EKF acceptance.
"""
import json
import math
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseWithCovarianceStamped
from std_msgs.msg import String
from std_srvs.srv import SetBool
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rosgraph_msgs.msg import Clock
from autoware_adapi_v1_msgs.msg import OperationModeState, MrmState
from rclpy.qos import QoSProfile, DurabilityPolicy

from .handoff_gate import ContinuityGate
from .source_health import selected_source_health


class NdtWarmupHandoff(Node):
    def __init__(self):
        super().__init__('eagleye_ndt_warmup_handoff')
        def parameter(name, default):
            return self.declare_parameter(name, default).value
        self.enabled = parameter('enable_handoff', False)
        self.publish_health = parameter('publish_source_health', False)
        self.topic = parameter('eagleye_pose_topic',
                              '/localization/pose_estimator/eagleye/pose_with_covariance/to_relay')
        self.service = parameter('ndt_trigger_service', '/localization/pose_estimator/trigger_node')
        self.gate = ContinuityGate(parameter('continuous_pose_duration_s', 5.0),
                                   parameter('minimum_pose_samples', 80),
                                   parameter('maximum_pose_gap_s', .5),
                                   parameter('maximum_pose_step_m', 2.0))
        self.state = 'waiting_for_eagleye' if self.enabled else 'disabled'
        self.ready_at = None
        self.future = None
        self.last_stamp_s = None
        self.pose_valid = False
        self.sim_clock_s = None
        self.request_stamp_s = None
        self.response_stamp_s = None
        self.error = None
        self.native_diagnostics = {}
        self.operation_mode = None
        self.mrm_state = None
        self.publisher = self.create_publisher(String, '/eagleye_adapter/ndt_handoff_status', 10)
        self.health_publisher = self.create_publisher(DiagnosticArray, '/diagnostics', 10)
        self.client = self.create_client(SetBool, self.service)
        self.subscription = self.create_subscription(PoseWithCovarianceStamped, self.topic,
                                                     self.pose, 50)
        self.create_subscription(DiagnosticArray, '/diagnostics', self.diagnostics, 50)
        from rclpy.qos import qos_profile_sensor_data
        self.create_subscription(Clock, '/clock', self.clock, qos_profile_sensor_data)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OperationModeState, '/api/operation_mode/state', self.mode, qos)
        self.create_subscription(MrmState, '/api/fail_safe/mrm_state', self.mrm, qos)
        self.timer = self.create_timer(.2, self.tick)
        self.report('created')

    def pose(self, message):
        stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
        p, q = message.pose.pose.position, message.pose.pose.orientation
        quaternion_norm = sum(v*v for v in (q.x, q.y, q.z, q.w))
        valid = (math.isfinite(stamp) and stamp > 0 and message.header.frame_id == 'map'
                 and all(math.isfinite(v) for v in (p.x, p.y, p.z))
                 and math.isfinite(quaternion_norm)
                 and abs(quaternion_norm - 1.0) < .01
                 and all(math.isfinite(v) for v in message.pose.covariance))
        self.last_stamp_s = stamp if math.isfinite(stamp) else None
        self.pose_valid = valid
        if self.state != 'waiting_for_eagleye':
            return
        ready = self.gate.update(stamp if valid else float('nan'), (p.x, p.y, p.z))
        if ready:
            self.state = 'waiting_for_service'
            self.ready_at = time.monotonic()
            self.report('continuous_eagleye_output')

    def tick(self):
        if self.state == 'waiting_for_service':
            if time.monotonic() - self.ready_at > 15:
                self.state, self.error = 'failed', 'native trigger service unavailable for 15 seconds'
                self.report('failure')
            elif self.client.service_is_ready():
                request = SetBool.Request()
                request.data = False
                self.request_stamp_s = self.last_stamp_s
                self.future = self.client.call_async(request)
                self.state = 'request_pending'
                self.report('ndt_deactivation_requested')
                self.future.add_done_callback(self.response)
        elif self.state == 'request_pending' and time.monotonic() - self.ready_at > 20:
            self.state, self.error = 'failed', 'native trigger response timeout; NDT state unknown'
            self.report('failure')
        self.report('status', log=False)
        if self.publish_health:
            health = selected_source_health(self.sim_clock_s, self.state,
                                             self.native_diagnostics, self.last_stamp_s,
                                             self.pose_valid)
            status = DiagnosticStatus()
            status.name = 'eagleye_ndt_warmup_handoff: selected_pose_source'
            status.hardware_id = 'eagleye_ndt_warmup_handoff'
            status.level = (bytes([health['level']]) if isinstance(status.level, bytes)
                            else health['level'])
            status.message = health['reason']
            status.values = [KeyValue(key='selected_source', value=health['selected_source']),
                             KeyValue(key='handoff_state', value=self.state)]
            array = DiagnosticArray()
            if self.sim_clock_s is not None:
                ns = round(self.sim_clock_s * 1e9)
                array.header.stamp.sec, array.header.stamp.nanosec = divmod(ns, 10**9)
            array.status = [status]
            self.health_publisher.publish(array)

    def clock(self, message):
        self.sim_clock_s = message.clock.sec + message.clock.nanosec * 1e-9

    @staticmethod
    def number(value):
        return int.from_bytes(value, 'little') if isinstance(value, bytes) else int(value)

    def diagnostics(self, message):
        stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
        for status in message.status:
            if 'ekf_localizer' in status.name or ('ndt_scan_matcher' in status.name
                                                 and 'scan_matching_status' in status.name):
                self.native_diagnostics[status.name] = dict(
                    stamp_s=stamp, level=self.number(status.level), message=status.message,
                    values={item.key: item.value for item in status.values})

    def mode(self, message):
        self.operation_mode = dict(mode=self.number(message.mode),
                                   autonomous_available=message.is_autonomous_mode_available,
                                   in_transition=message.is_in_transition)

    def mrm(self, message):
        self.mrm_state = dict(state=self.number(message.state), behavior=self.number(message.behavior))

    def response(self, future):
        try:
            response = future.result()
            if self.state != 'request_pending':
                self.report('late_response_state_unknown')
                return
            if response.success:
                self.state = 'ndt_deactivated'
                self.response_stamp_s = self.last_stamp_s
            else:
                self.state, self.error = 'failed', response.message
            self.report('native_trigger_response')
        except Exception as error:
            self.state, self.error = 'failed', str(error)
            self.report('failure')

    def report(self, event, log=True):
        record = dict(event=event, state=self.state, enabled=self.enabled,
                      last_eagleye_stamp_s=self.last_stamp_s,
                      stable_pose_samples=self.gate.count,
                      ndt_trigger_service=self.service, request_data=False,
                      request_eagleye_stamp_s=self.request_stamp_s,
                      response_eagleye_stamp_s=self.response_stamp_s, error=self.error,
                      operation_mode=self.operation_mode, mrm_state=self.mrm_state,
                      native_diagnostics=self.native_diagnostics,
                      selected_source_health=(selected_source_health(
                          self.sim_clock_s, self.state, self.native_diagnostics,
                          self.last_stamp_s, self.pose_valid) if self.publish_health else None))
        message = String()
        message.data = json.dumps(record, allow_nan=False)
        self.publisher.publish(message)
        if log:
            self.get_logger().info(message.data)


def main():
    rclpy.init()
    node = NdtWarmupHandoff()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
