#pragma once
#include "eagleye_coordinate/eagleye_coordinate.hpp"
#include "eagleye_navigation/eagleye_navigation.hpp"
void heading_estimate_curve_filtered(rtklib_msgs::msg::RtklibNav,sensor_msgs::msg::Imu,geometry_msgs::msg::TwistStamped,eagleye_msgs::msg::YawrateOffset,eagleye_msgs::msg::YawrateOffset,eagleye_msgs::msg::SlipAngle,eagleye_msgs::msg::Heading,HeadingParameter,HeadingStatus*,eagleye_msgs::msg::Heading*);
