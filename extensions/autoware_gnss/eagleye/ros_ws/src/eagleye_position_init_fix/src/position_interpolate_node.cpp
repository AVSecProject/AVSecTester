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
 * position_interpolate.cpp
 * Author MapIV Sekino
 */

#include "rclcpp/rclcpp.hpp"
#include "eagleye_coordinate/eagleye_coordinate.hpp"
#include "eagleye_navigation/eagleye_navigation.hpp"
// TRACE_BEGIN
#include "interpolation_trace.hpp"
#include "position_interpolate_fixed.hpp"
// TRACE_END

static eagleye_msgs::msg::Position enu_absolute_pos;
static geometry_msgs::msg::Vector3Stamped enu_vel;
static eagleye_msgs::msg::Height height;
static eagleye_msgs::msg::Position gnss_smooth_pos;
static nmea_msgs::msg::Gpgga gga;


static eagleye_msgs::msg::Position enu_absolute_pos_interpolate;
static sensor_msgs::msg::NavSatFix eagleye_fix;
rclcpp::Publisher<eagleye_msgs::msg::Position>::SharedPtr pub1;
rclcpp::Publisher<sensor_msgs::msg::NavSatFix>::SharedPtr pub2;

struct PositionInterpolateParameter position_interpolate_parameter;
struct PositionInterpolateStatus position_interpolate_status;

void gga_callback(const nmea_msgs::msg::Gpgga::ConstSharedPtr msg)
{
  gga = *msg;
}

void enu_absolute_pos_callback(const eagleye_msgs::msg::Position::ConstSharedPtr msg)
{
  enu_absolute_pos = *msg;
}

void gnss_smooth_pos_enu_callback(const eagleye_msgs::msg::Position::ConstSharedPtr msg)
{
  gnss_smooth_pos = *msg;
}

void height_callback(const eagleye_msgs::msg::Height::ConstSharedPtr msg)
{
  height = *msg;
}

void enu_vel_callback(const geometry_msgs::msg::Vector3Stamped::ConstSharedPtr msg)
{
  rclcpp::Time ros_clock(gga.header.stamp);
  auto gga_time = ros_clock.seconds();

  enu_vel = *msg;
  enu_absolute_pos_interpolate.header = msg->header;
  enu_absolute_pos_interpolate.header.frame_id = "base_link";
  eagleye_fix.header = msg->header;
  eagleye_fix.header.frame_id = "gnss";
// TRACE_BEGIN
  const auto trace_pre_count=position_interpolate_status.position_estimate_status_count;
  const auto trace_pre_last=position_interpolate_status.time_last;
  const auto trace_pre_abs_last=position_interpolate_status.position_stamp_last;
  const auto trace_pre_px=position_interpolate_status.provisional_enu_pos_x;
  const auto trace_pre_py=position_interpolate_status.provisional_enu_pos_y;
  const auto trace_pre_ox=enu_absolute_pos_interpolate.enu_pos.x;
  const auto trace_pre_oy=enu_absolute_pos_interpolate.enu_pos.y;
  const double trace_abs_t=rclcpp::Time(enu_absolute_pos.header.stamp).seconds();
  const auto trace_pre_match=trace_match(position_interpolate_status,trace_abs_t);
// TRACE_END
  position_interpolate_estimate_initialized(enu_absolute_pos,enu_vel,gnss_smooth_pos,height,position_interpolate_parameter,&position_interpolate_status,&enu_absolute_pos_interpolate,&eagleye_fix);
// TRACE_BEGIN
  static unsigned trace_calls=0;
  if (++trace_calls<=5000 && (enu_absolute_pos.status.enabled_status || trace_pre_count>0 || trace_calls%20==0)) {
    const auto trace_post_match=trace_match(position_interpolate_status,trace_abs_t);
    RCLCPP_INFO(rclcpp::get_logger("eagleye_position_interpolate"),
      "[EAGLEYE_INTERPOLATION] kind=position t=%lld absolute=%lld smooth=%lld height=%lld absolute_enabled=%d absolute_estimate=%d absolute_x=%.17g absolute_y=%.17g vx=%.17g vy=%.17g pre_count=%d post_count=%d pre_last=%.17g pre_absolute_last=%.17g pre_px=%.17g pre_py=%.17g pre_out_x=%.17g pre_out_y=%.17g pre_match_i=%d pre_match_x=%.17g pre_match_y=%.17g post_match_i=%d post_match_x=%.17g post_match_y=%.17g post_px=%.17g post_py=%.17g out_x=%.17g out_y=%.17g out_enabled=%d out_estimate=%d buffers=%zu",
      static_cast<long long>(trace_ns(msg->header.stamp)),static_cast<long long>(trace_ns(enu_absolute_pos.header.stamp)),static_cast<long long>(trace_ns(gnss_smooth_pos.header.stamp)),static_cast<long long>(trace_ns(height.header.stamp)),
      enu_absolute_pos.status.enabled_status,enu_absolute_pos.status.estimate_status,enu_absolute_pos.enu_pos.x,enu_absolute_pos.enu_pos.y,enu_vel.vector.x,enu_vel.vector.y,
      trace_pre_count,position_interpolate_status.position_estimate_status_count,trace_pre_last,trace_pre_abs_last,trace_pre_px,trace_pre_py,trace_pre_ox,trace_pre_oy,
      trace_pre_match.index,trace_pre_match.x,trace_pre_match.y,trace_post_match.index,trace_post_match.x,trace_post_match.y,
      position_interpolate_status.provisional_enu_pos_x,position_interpolate_status.provisional_enu_pos_y,enu_absolute_pos_interpolate.enu_pos.x,enu_absolute_pos_interpolate.enu_pos.y,
      enu_absolute_pos_interpolate.status.enabled_status,enu_absolute_pos_interpolate.status.estimate_status,position_interpolate_status.imu_stamp_buffer.size());
  }
// TRACE_END
  if (enu_absolute_pos.status.enabled_status == true && enu_absolute_pos_interpolate.status.enabled_status == true)
  {
    pub1->publish(enu_absolute_pos_interpolate);
    pub2->publish(eagleye_fix);
  }
  else if (gga_time != 0)
  {
    sensor_msgs::msg::NavSatFix fix;
    fix.header = gga.header;
    fix.latitude = gga.lat;
    fix.longitude = gga.lon;
    fix.altitude = gga.alt + gga.undulation;
    pub2->publish(fix);
  }
}

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  auto node = rclcpp::Node::make_shared("eagleye_position_interpolate");

  std::string subscribe_gga_topic_name = "gnss/gga";

  std::string yaml_file;
  node->declare_parameter("yaml_file",yaml_file);
  node->get_parameter("yaml_file",yaml_file);
  std::cout << "yaml_file: " << yaml_file << std::endl;

  try
  {
    YAML::Node conf = YAML::LoadFile(yaml_file);

    position_interpolate_parameter.imu_rate = conf["/**"]["ros__parameters"]["common"]["imu_rate"].as<double>();
    position_interpolate_parameter.stop_judgment_threshold = conf["/**"]["ros__parameters"]["common"]["stop_judgment_threshold"].as<double>();
    position_interpolate_parameter.sync_search_period = conf["/**"]["ros__parameters"]["position_interpolate"]["sync_search_period"].as<double>();

    std::cout << "imu_rate " << position_interpolate_parameter.imu_rate << std::endl;
    std::cout << "stop_judgment_threshold " << position_interpolate_parameter.stop_judgment_threshold << std::endl;
    std::cout << "sync_search_period " << position_interpolate_parameter.sync_search_period << std::endl;
  }
  catch (YAML::Exception& e)
  {
    std::cerr << "\033[1;31mheading_interpolate Node YAML Error: " << e.msg << "\033[0m" << std::endl;
    exit(3);
  }


  auto sub1 = node->create_subscription<geometry_msgs::msg::Vector3Stamped>("enu_vel", rclcpp::QoS(10), enu_vel_callback); //ros::TransportHints().tcpNoDelay()
  auto sub2 = node->create_subscription<eagleye_msgs::msg::Position>("enu_absolute_pos", rclcpp::QoS(10), enu_absolute_pos_callback); //ros::TransportHints().tcpNoDelay()
  auto sub3 = node->create_subscription<eagleye_msgs::msg::Position>("gnss_smooth_pos_enu", rclcpp::QoS(10), gnss_smooth_pos_enu_callback); //ros::TransportHints().tcpNoDelay()
  auto sub4 = node->create_subscription<eagleye_msgs::msg::Height>("height", rclcpp::QoS(10), height_callback); //ros::TransportHints().tcpNoDelay()
  auto sub5 = node->create_subscription<nmea_msgs::msg::Gpgga>(subscribe_gga_topic_name, rclcpp::QoS(10), gga_callback); //ros::TransportHints().tcpNoDelay()
  pub1 = node->create_publisher<eagleye_msgs::msg::Position>("enu_absolute_pos_interpolate", rclcpp::QoS(10));
  pub2 = node->create_publisher<sensor_msgs::msg::NavSatFix>("fix", rclcpp::QoS(10));

  rclcpp::spin(node);

  return 0;
}
