"""Insert diagnostic records into the pinned external Autoware EKF build."""
import hashlib
from pathlib import Path
import sys

source = Path(sys.argv[1])
original = source.read_bytes()
if hashlib.sha256(original).hexdigest() != "77712704ed90b0625c4069d866cdfe630cdbdb7b60beaef4eecb3845c8e96df7":
    raise ValueError("The EKF source differs from the audited Autoware revision")


def insert_once(code, anchor, replacement):
    if code.count(anchor) != 1:
        raise ValueError(f"Expected one trace insertion site for {anchor!r}")
    return code.replace(anchor, replacement)


code = original.decode()
anchor = "using std::placeholders::_1;\n"
code = insert_once(code, anchor, anchor + '''
namespace
{
void trace_pose(
  const rclcpp::Logger & logger, const char * event, const rclcpp::Time & now,
  const geometry_msgs::msg::PoseWithCovarianceStamped & pose)
{
  const auto & point = pose.pose.pose.position;
  const auto & covariance = pose.pose.covariance;
  const auto stamp = rclcpp::Time(pose.header.stamp).nanoseconds();
  RCLCPP_INFO(
    logger,
    "[AVSECTESTER_EKF_POSE] %s sim=%lld stamp=%lld x=%.17g y=%.17g var_x=%.17g var_y=%.17g",
    event, static_cast<long long>(now.nanoseconds()), static_cast<long long>(stamp),
    point.x, point.y, covariance[0], covariance[7]);
}
}  // namespace
''')
anchor = '      bool is_updated = ekf_module_->measurement_update_pose(*pose, current_time, pose_diag_info_);\n'
code = insert_once(code, anchor, anchor + '''      trace_pose(get_logger(), is_updated ? "updated" : "rejected", current_time, *pose);
''')
anchor = '  pose_queue_.push(msg);\n'
code = insert_once(code, anchor, anchor + '''  trace_pose(get_logger(), "received", now(), *msg);
''')
anchor = '    pose_queue_.pop();\n'
code = insert_once(code, anchor, '''    const auto discarded_pose = pose_queue_.pop();
    trace_pose(get_logger(), "overflow_drop", now(), *discarded_pose);
''')
source.write_text(code)
