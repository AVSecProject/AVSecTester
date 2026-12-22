#include "eagleye_navigation/eagleye_navigation.hpp"
#include "stamp_join.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

static void require(bool value,const char* message) {if(!value)throw std::runtime_error(message);}
static double exercise(int lag,double injected_bias) {
  YawrateOffsetParameter p{};
  p.imu_rate=20.;p.gnss_rate=20.;p.moving_judgment_threshold=2.78;
  p.estimated_minimum_interval=2.;p.estimated_maximum_interval=30.;
  p.gnss_receiving_threshold=.25;p.outlier_threshold=.002;
  YawrateOffsetStatus status{};
  eagleye_msgs::msg::YawrateOffset stop,out;
  eagleye_msgs::msg::Heading heading;
  geometry_msgs::msg::TwistStamped velocity;
  sensor_msgs::msg::Imu imu;
  velocity.twist.linear.x=4.;stop.status.enabled_status=true;
  heading.status.enabled_status=true;heading.status.estimate_status=true;
  constexpr double dt=.05,a=.001;
  for(int i=1;i<=1000;++i) {
    const auto ns=1000000000LL+50000000LL*i;
    imu.header.stamp.sec=ns/1000000000LL;imu.header.stamp.nanosec=ns%1000000000LL;
    const double t=i*dt,h=(i-lag)*dt;
    imu.angular_velocity.z=2*a*t+injected_bias;
    heading.heading_angle=a*h*(h+dt);
    yaw_rate_offset_estimate(velocity,stop,heading,imu,p,&status,&out);
  }
  require(out.status.enabled_status,"Native bias estimator never enabled");
  const double expected=-injected_bias-2*a*dt*lag;
  require(std::abs(out.yaw_rate_offset-expected)<2e-10,"Unexpected native least-squares bias");
  return out.yaw_rate_offset;
}
int main() {
  const auto aligned=exercise(0,0.),stale=exercise(1,0.);
  require(std::abs(aligned)<2e-10,"Aligned zero-bias gyro changed");
  require(std::abs(stale)>9e-5,"Prior-frame heading did not reproduce false bias");
  exercise(2,0.);exercise(0,.0003);exercise(0,-.0003);
  using Join=measured_time::Join<sensor_msgs::msg::Imu,geometry_msgs::msg::TwistStamped,eagleye_msgs::msg::Heading,eagleye_msgs::msg::YawrateOffset>;
  std::array<int,4> order{0,1,2,3};int permutations=0;
  do {
    Join join;
    sensor_msgs::msg::Imu imu;geometry_msgs::msg::TwistStamped wheel;
    eagleye_msgs::msg::Heading heading;eagleye_msgs::msg::YawrateOffset stop;
    imu.header.stamp.sec=wheel.header.stamp.sec=heading.header.stamp.sec=stop.header.stamp.sec=1;
    int count=0;
    for(int event:order) {
      if(event==0)join.trigger(imu);
      else if(event==1)join.input<0>(wheel);
      else if(event==2)join.input<1>(heading);
      else join.input<2>(stop);
      while(auto item=join.pop()) {
        require(measured_time::stamp(std::get<0>(*item))==measured_time::stamp(std::get<1>(*item)),"Wheel mismatch");
        require(measured_time::stamp(std::get<0>(*item))==measured_time::stamp(std::get<2>(*item)),"Heading mismatch");
        require(measured_time::stamp(std::get<0>(*item))==measured_time::stamp(std::get<3>(*item)),"Stop-bias mismatch");
        ++count;
      }
    }
    require(count==1 && join.dropped==0 && join.late==0 && join.out_of_order==0,"Delivery-order dependence");
    ++permutations;
  }while(std::next_permutation(order.begin(),order.end()));
  std::cout<<"PASS:5 native regression invariants and "<<permutations<<" exact-join arrival orders; aligned="<<aligned<<" stale="<<stale<<" rad/s\n";
}
