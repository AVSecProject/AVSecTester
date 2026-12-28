#pragma once
#include "eagleye_navigation/eagleye_navigation.hpp"
void heading_interpolate_consistent(const sensor_msgs::msg::Imu imu, const geometry_msgs::msg::TwistStamped velocity,
  const eagleye_msgs::msg::YawrateOffset yaw_rate_offset_stop, const eagleye_msgs::msg::YawrateOffset yaw_rate_offset, const eagleye_msgs::msg::Heading heading,
  const eagleye_msgs::msg::SlipAngle slip_angle,const HeadingInterpolateParameter heading_interpolate_parameter, HeadingInterpolateStatus* heading_interpolate_status,
  eagleye_msgs::msg::Heading* heading_interpolate);
