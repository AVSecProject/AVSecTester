// Copyright (c) 2019, Map IV, Inc.
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
// * Redistributions of source code must retain the above copyright notice,
//   this list of conditions and the following disclaimer.
// * Redistributions in binary form must reproduce the above copyright notice,
//   this list of conditions and the following disclaimer in the documentation
//   and/or other materials provided with the distribution.
// * Neither the name of the Map IV, Inc. nor the names of its contributors
//   may be used to endorse or promote products derived from this software
//   without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
// ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
// WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL COPYRIGHT HOLDER BE LIABLE FOR ANY
// DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
// ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

/*
 * trajectory.cpp
 * Author MapIV Sekino
 */

#include "rclcpp/rclcpp.hpp"
#include "consumption_trace.hpp"
#include "stamp_join.hpp"
#include "eagleye_coordinate/eagleye_coordinate.hpp"
#include "eagleye_navigation/eagleye_navigation.hpp"

static sensor_msgs::msg::Imu imu;
static geometry_msgs::msg::TwistStamped velocity;
static eagleye_msgs::msg::StatusStamped velocity_status;
static geometry_msgs::msg::TwistStamped correction_velocity;
static eagleye_msgs::msg::VelocityScaleFactor velocity_scale_factor;
static eagleye_msgs::msg::Heading heading_interpolate_3rd;
static eagleye_msgs::msg::YawrateOffset yaw_rate_offset_stop;
static eagleye_msgs::msg::YawrateOffset yaw_rate_offset_2nd;
static eagleye_msgs::msg::Pitching pitching;

static geometry_msgs::msg::Vector3Stamped enu_vel;
static eagleye_msgs::msg::Position enu_relative_pos;
static geometry_msgs::msg::TwistStamped eagleye_twist;
static geometry_msgs::msg::TwistWithCovarianceStamped eagleye_twist_with_covariance;
rclcpp::Publisher<geometry_msgs::msg::Vector3Stamped>::SharedPtr pub1;
rclcpp::Publisher<eagleye_msgs::msg::Position>::SharedPtr pub2;
rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr pub3;
rclcpp::Publisher<geometry_msgs::msg::TwistWithCovarianceStamped>::SharedPtr pub4;

struct TrajectoryParameter trajectory_parameter;
struct TrajectoryStatus trajectory_status;

static double timer_update_rate = 10;
static double th_deadlock_time = 1;

static double imu_time_last,velocity_time_last;
static bool input_status;

static bool use_can_less_mode;

static std::string node_name = "eagleye_trajectory";

using AlignedJoin = measured_time::Join<sensor_msgs::msg::Imu, geometry_msgs::msg::TwistStamped, eagleye_msgs::msg::VelocityScaleFactor, eagleye_msgs::msg::Heading, eagleye_msgs::msg::Pitching>;
static AlignedJoin aligned_join;
static void aligned_drain();
static measured_time::History<eagleye_msgs::msg::YawrateOffset> aligned_history_yaw_rate_offset_stop;
static measured_time::History<eagleye_msgs::msg::YawrateOffset> aligned_history_yaw_rate_offset_2nd;
static measured_time::History<eagleye_msgs::msg::StatusStamped> aligned_history_velocity_status;

void correction_velocity_callback(const geometry_msgs::msg::TwistStamped::ConstSharedPtr msg)
{
  correction_velocity = *msg;
  aligned_join.input<0>(*msg);
  aligned_drain();
}

void velocity_status_callback(const eagleye_msgs::msg::StatusStamped::ConstSharedPtr msg)
{
  velocity_status = *msg;
  aligned_history_velocity_status.put(*msg);
  aligned_drain();
}

void velocity_scale_factor_callback(const eagleye_msgs::msg::VelocityScaleFactor::ConstSharedPtr msg)
{
  velocity_scale_factor = *msg;
  aligned_join.input<1>(*msg);
  aligned_drain();
}

void heading_interpolate_3rd_callback(const eagleye_msgs::msg::Heading::ConstSharedPtr msg)
{
  heading_interpolate_3rd = *msg;
  aligned_join.input<2>(*msg);
  aligned_drain();
}

void yaw_rate_offset_stop_callback(const eagleye_msgs::msg::YawrateOffset::ConstSharedPtr msg)
{
  yaw_rate_offset_stop = *msg;
  aligned_history_yaw_rate_offset_stop.put(*msg);
  aligned_drain();
}

void yaw_rate_offset_2nd_callback(const eagleye_msgs::msg::YawrateOffset::ConstSharedPtr msg)
{
  yaw_rate_offset_2nd = *msg;
  aligned_history_yaw_rate_offset_2nd.put(*msg);
  aligned_drain();
}

void pitching_callback(const eagleye_msgs::msg::Pitching::ConstSharedPtr msg)
{
  pitching = *msg;
  aligned_join.input<3>(*msg);
  aligned_drain();
}

void velocity_callback(const geometry_msgs::msg::TwistStamped::ConstSharedPtr msg)
{
  velocity = *msg;
}

void on_timer()
{
  rclcpp::Time imu_clock(imu.header.stamp);
  double imu_time = imu_clock.seconds();
  rclcpp::Time velocity_clock(velocity.header.stamp);
  double velocity_time = velocity_clock.seconds();
  if (std::abs(imu_time - imu_time_last) < th_deadlock_time &&
      std::abs(velocity_time - velocity_time_last) < th_deadlock_time &&
      std::abs(velocity_time - imu_time) < th_deadlock_time)
  {
    input_status = true;
  }
  else
  {
    input_status = false;
    RCLCPP_WARN(rclcpp::get_logger(node_name), "Twist is missing the required input topics.");
  }

  if (imu_time != imu_time_last) imu_time_last = imu_time;
  if (velocity_time != velocity_time_last) velocity_time_last = velocity_time;
}

void aligned_process_trigger(const sensor_msgs::msg::Imu::ConstSharedPtr msg)
{
  if(use_can_less_mode && !velocity_status.status.enabled_status) return;

  eagleye_msgs::msg::StatusStamped velocity_enable_status;
  if(use_can_less_mode)
  {
    velocity_enable_status = velocity_status;
  }
  else
  {
    velocity_enable_status.header = velocity_scale_factor.header;
    velocity_enable_status.status = velocity_scale_factor.status;
  }

  imu = *msg;
  if(input_status)
  {
    enu_vel.header = msg->header;
    enu_vel.header.frame_id = "gnss";
    enu_relative_pos.header = msg->header;
    enu_relative_pos.header.frame_id = "base_link";
    eagleye_twist.header = msg->header;
    eagleye_twist.header.frame_id = "base_link";
    eagleye_twist_with_covariance.header = msg->header;
    eagleye_twist_with_covariance.header.frame_id = "base_link";
    trajectory3d_estimate(imu,correction_velocity,velocity_enable_status,heading_interpolate_3rd,yaw_rate_offset_stop,yaw_rate_offset_2nd,pitching,
      trajectory_parameter,&trajectory_status,&enu_vel,&enu_relative_pos,&eagleye_twist, &eagleye_twist_with_covariance);

    if (consumed_trace_tick()) {
      RCLCPP_INFO(rclcpp::get_logger(node_name), "[EAGLEYE_CONSUMED] kind=trajectory t=%lld velocity=%lld scale=%lld heading=%lld pitch=%lld gyro_bias=%lld speed=%.17g heading_rad=%.17g pitch_rad=%.17g imu_wz=%.17g bias=%.17g out_vx=%.17g out_vy=%.17g out_vz=%.17g",
        consumed_ns(msg->header.stamp), consumed_ns(correction_velocity.header.stamp), consumed_ns(velocity_scale_factor.header.stamp), consumed_ns(heading_interpolate_3rd.header.stamp), consumed_ns(pitching.header.stamp), consumed_ns(yaw_rate_offset_2nd.header.stamp),
        correction_velocity.twist.linear.x, heading_interpolate_3rd.heading_angle, pitching.pitching_angle, imu.angular_velocity.z, yaw_rate_offset_2nd.yaw_rate_offset, enu_vel.vector.x, enu_vel.vector.y, enu_vel.vector.z);
    }
    if (heading_interpolate_3rd.status.enabled_status)
    {
      pub1->publish(enu_vel);
      pub2->publish(enu_relative_pos);
    }
    pub3->publish(eagleye_twist);
    pub4->publish(eagleye_twist_with_covariance);
  }
}

static void aligned_drain() {
  while (auto item = aligned_join.pop()) {
    const auto &trigger = std::get<0>(*item);
    const auto time_ns = measured_time::stamp(trigger);
    correction_velocity = std::get<1>(*item);
    velocity_scale_factor = std::get<2>(*item);
    heading_interpolate_3rd = std::get<3>(*item);
    pitching = std::get<4>(*item);
    yaw_rate_offset_stop = aligned_history_yaw_rate_offset_stop.causal(time_ns, true);
    yaw_rate_offset_2nd = aligned_history_yaw_rate_offset_2nd.causal(time_ns, true);
    velocity_status = aligned_history_velocity_status.causal(time_ns, true);
    aligned_process_trigger(std::make_shared<sensor_msgs::msg::Imu>(trigger));
    if (aligned_join.processed == 1 || aligned_join.processed % 100 == 0) {
      RCLCPP_INFO(rclcpp::get_logger(node_name), "[EAGLEYE_JOIN] kind=trajectory processed=%llu dropped=%llu late=%llu out_of_order=%llu waiting=%zu",
        static_cast<unsigned long long>(aligned_join.processed), static_cast<unsigned long long>(aligned_join.dropped),
        static_cast<unsigned long long>(aligned_join.late), static_cast<unsigned long long>(aligned_join.out_of_order), aligned_join.waiting());
    }
  }
}
void imu_callback(const sensor_msgs::msg::Imu::ConstSharedPtr msg) {
  if (!heading_interpolate_3rd.status.enabled_status) { aligned_process_trigger(msg); return; }
  aligned_join.trigger(*msg);
  aligned_drain();
}

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  auto node = rclcpp::Node::make_shared(node_name);

  std::string subscribe_twist_topic_name = "vehicle/twist";

  std::string yaml_file;
  node->declare_parameter("yaml_file",yaml_file);
  node->get_parameter("yaml_file",yaml_file);
  std::cout << "yaml_file: " << yaml_file << std::endl;

  try
  {
    YAML::Node conf = YAML::LoadFile(yaml_file);

    use_can_less_mode = conf["/**"]["ros__parameters"]["use_can_less_mode"].as<bool>();
    trajectory_parameter.stop_judgment_threshold = conf["/**"]["ros__parameters"]["common"]["stop_judgment_threshold"].as<double>();
    trajectory_parameter.curve_judgment_threshold = conf["/**"]["ros__parameters"]["trajectory"]["curve_judgment_threshold"].as<double>();
    trajectory_parameter.sensor_noise_velocity = conf["/**"]["ros__parameters"]["trajectory"]["sensor_noise_velocity"].as<double>();
    trajectory_parameter.sensor_scale_noise_velocity = conf["/**"]["ros__parameters"]["trajectory"]["sensor_scale_noise_velocity"].as<double>();
    trajectory_parameter.sensor_noise_yaw_rate = conf["/**"]["ros__parameters"]["trajectory"]["sensor_noise_yaw_rate"].as<double>();
    trajectory_parameter.sensor_bias_noise_yaw_rate = conf["/**"]["ros__parameters"]["trajectory"]["sensor_bias_noise_yaw_rate"].as<double>();
    timer_update_rate = conf["/**"]["ros__parameters"]["trajectory"]["timer_update_rate"].as<double>();
    // deadlock_threshold = conf["/**"]["ros__parameters"]["trajectory"]["deadlock_threshold"].as<double>();

    std::cout<< "use_can_less_mode " << use_can_less_mode << std::endl;

    std::cout<< "subscribe_twist_topic_name " << subscribe_twist_topic_name << std::endl;

    std::cout << "stop_judgment_threshold " << trajectory_parameter.stop_judgment_threshold << std::endl;

    std::cout << "curve_judgment_threshold " << trajectory_parameter.curve_judgment_threshold << std::endl;

    std::cout << "sensor_noise_velocity " << trajectory_parameter.sensor_noise_velocity << std::endl;
    std::cout << "sensor_scale_noise_velocity " << trajectory_parameter.sensor_scale_noise_velocity << std::endl;
    std::cout << "sensor_noise_yaw_rate " << trajectory_parameter.sensor_noise_yaw_rate << std::endl;
    std::cout << "sensor_bias_noise_yaw_rate " << trajectory_parameter.sensor_bias_noise_yaw_rate << std::endl;

    std::cout << "timer_update_rate " << timer_update_rate << std::endl;
    // std::cout << "deadlock_threshold " << deadlock_threshold << std::endl;
  }
  catch (YAML::Exception& e)
  {
    std::cerr << "\033[1;31mtrajectory Node YAML Error: " << e.msg << "\033[0m" << std::endl;
    exit(3);
  }

  auto sub1 = node->create_subscription<sensor_msgs::msg::Imu>("imu/data_tf_converted", 1000, imu_callback);
  auto sub2 = node->create_subscription<geometry_msgs::msg::TwistStamped>(subscribe_twist_topic_name, rclcpp::QoS(10), velocity_callback);
  auto sub3 = node->create_subscription<geometry_msgs::msg::TwistStamped>("velocity", rclcpp::QoS(10), correction_velocity_callback);
  auto sub4 = node->create_subscription<eagleye_msgs::msg::StatusStamped>("velocity_status", rclcpp::QoS(10), velocity_status_callback);
  auto sub5 = node->create_subscription<eagleye_msgs::msg::VelocityScaleFactor>("velocity_scale_factor", rclcpp::QoS(10), velocity_scale_factor_callback);
  auto sub6 = node->create_subscription<eagleye_msgs::msg::Heading>("heading_interpolate_3rd", rclcpp::QoS(10), heading_interpolate_3rd_callback);
  auto sub7 = node->create_subscription<eagleye_msgs::msg::YawrateOffset>("yaw_rate_offset_stop", rclcpp::QoS(10), yaw_rate_offset_stop_callback);
  auto sub8 = node->create_subscription<eagleye_msgs::msg::YawrateOffset>("yaw_rate_offset_2nd", rclcpp::QoS(10), yaw_rate_offset_2nd_callback);
  auto sub9 = node->create_subscription<eagleye_msgs::msg::Pitching>("pitching", rclcpp::QoS(10), pitching_callback);
  pub1 = node->create_publisher<geometry_msgs::msg::Vector3Stamped>("enu_vel", 1000);
  pub2 = node->create_publisher<eagleye_msgs::msg::Position>("enu_relative_pos", 1000);
  pub3 = node->create_publisher<geometry_msgs::msg::TwistStamped>("twist", 1000);
  pub4 = node->create_publisher<geometry_msgs::msg::TwistWithCovarianceStamped>("twist_with_covariance", 1000);

  double delta_time = 1.0 / static_cast<double>(timer_update_rate);
  auto timer_callback = std::bind(on_timer);
  const auto period_ns =
    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(delta_time));
  auto timer = std::make_shared<rclcpp::GenericTimer<decltype(timer_callback)>>(
    node->get_clock(), period_ns, std::move(timer_callback),
    node->get_node_base_interface()->get_context());
  node->get_node_timers_interface()->add_timer(timer, nullptr);

  rclcpp::spin(node);

  return 0;
}
