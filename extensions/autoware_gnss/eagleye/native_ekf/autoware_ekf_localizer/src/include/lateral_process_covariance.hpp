// Optional covariance-only no-lateral-model residual, own research overlay.
#pragma once
#include <Eigen/Core>
#include <cmath>
namespace autoware::ekf_localizer {
inline Eigen::Matrix2d lateral_position_process_covariance(double yaw, double vx, double dt, double ratio) {
  if (ratio == 0.0 || vx == 0.0 || dt == 0.0) return Eigen::Matrix2d::Zero();
  const Eigen::Vector2d direction(-std::sin(yaw), std::cos(yaw));
  const double position_std = ratio * vx * dt;
  const double variance = position_std * position_std;
  Eigen::Matrix2d covariance;
  covariance(0,0) = variance * direction.x() * direction.x();
  covariance(1,1) = variance * direction.y() * direction.y();
  const double cross = variance * direction.x() * direction.y();
  covariance(0,1) = cross;
  covariance(1,0) = cross;
  return covariance;
}
}
