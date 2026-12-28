#pragma once
#include <cstdint>
#include <string>
static std::string trace_stage="unset";
static int64_t trace_ns(const builtin_interfaces::msg::Time &s) { return static_cast<int64_t>(s.sec)*1000000000LL+s.nanosec; }
struct TraceMatch { int index=-1; double x=0.; double y=0.; };
static TraceMatch trace_match(const PositionInterpolateStatus &s, double stamp) {
  TraceMatch m;
  for (size_t i=0;i<s.imu_stamp_buffer.size();++i) {
    if (s.imu_stamp_buffer[i]==stamp && i<s.provisional_enu_pos_x_buffer.size() && i<s.provisional_enu_pos_y_buffer.size()) {
      m.index=static_cast<int>(i);m.x=s.provisional_enu_pos_x_buffer[i];m.y=s.provisional_enu_pos_y_buffer[i];
    }
  }
  return m;
}
