#pragma once
#include <cstdlib>
#include <cstdint>
#include "rclcpp/rclcpp.hpp"
inline long long consumed_ns(const builtin_interfaces::msg::Time &t) {
  return static_cast<long long>(t.sec) * 1000000000LL + t.nanosec;
}
inline bool consumed_trace_tick() {
  static unsigned count = 0;
  return std::getenv("AVSECTESTER_EAGLEYE_CONSUMPTION_TRACE") != nullptr && count++ < 12000;
}
