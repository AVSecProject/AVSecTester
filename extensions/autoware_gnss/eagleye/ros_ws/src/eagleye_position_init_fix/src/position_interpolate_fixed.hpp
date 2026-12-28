#pragma once
#include "eagleye_navigation/eagleye_navigation.hpp"
void position_interpolate_estimate_initialized(eagleye_msgs::msg::Position enu_absolute_pos, geometry_msgs::msg::Vector3Stamped enu_vel, eagleye_msgs::msg::Position gnss_smooth_pos, eagleye_msgs::msg::Height height,PositionInterpolateParameter position_interpolate_parameter, PositionInterpolateStatus* position_interpolate_status, eagleye_msgs::msg::Position* enu_absolute_pos_interpolate,sensor_msgs::msg::NavSatFix* eagleye_fix);
