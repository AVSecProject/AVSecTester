#include "heading_curve.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
struct Result {double original,filtered,truth;bool estimate;};
Result scenario(double direction,bool mostly_curved,bool no_curves) {
 HeadingParameter p{};p.imu_rate=20;p.gnss_rate=20;p.stop_judgment_threshold=.01;p.moving_judgment_threshold=2.78;p.estimated_minimum_interval=10;p.estimated_maximum_interval=30;p.gnss_receiving_threshold=.25;p.outlier_threshold=.0524;p.outlier_ratio_threshold=.5;p.curve_judgment_threshold=.0873;p.init_STD=.0035;
 HeadingStatus a{},b{};eagleye_msgs::msg::Heading out_a{},out_b{},feedback{};eagleye_msgs::msg::YawrateOffset stop{},bias{};eagleye_msgs::msg::SlipAngle slip{};geometry_msgs::msg::TwistStamped speed{};speed.twist.linear.x=4;double body=1.0;
 for(int i=0;i<1000;++i){
  bool curve=!no_curves && i>=200 && i<(mostly_curved?999:700);double rate=curve?direction*.2:0; if(i>0)body+=rate*.05;
  sensor_msgs::msg::Imu imu{};imu.header.stamp.sec=1+i/20;imu.header.stamp.nanosec=(i%20)*50000000;imu.angular_velocity.z=rate;
  rtklib_msgs::msg::RtklibNav nav{};nav.header=imu.header;nav.tow=1000+i*50;nav.ecef_pos.x=6378137;double course=body+(curve?direction*M_PI/180:0);nav.ecef_vel.y=4*std::sin(course);nav.ecef_vel.z=4*std::cos(course);
  out_a.status.estimate_status=false;out_b.status.estimate_status=false;
  heading_estimate(nav,imu,speed,stop,bias,slip,feedback,p,&a,&out_a);
  heading_estimate_curve_filtered(nav,imu,speed,stop,bias,slip,feedback,p,&b,&out_b);
 }
 return {out_a.heading_angle,out_b.heading_angle,body,out_b.status.estimate_status};
}
int main(){
 for(double direction:{-1.,1.}){
  auto r=scenario(direction,false,false);double old=std::abs(std::atan2(std::sin(r.original-r.truth),std::cos(r.original-r.truth))),fixed=std::abs(std::atan2(std::sin(r.filtered-r.truth),std::cos(r.filtered-r.truth)));
  std::cout<<"turn sign "<<direction<<" original body error deg "<<old*180/M_PI<<" filtered "<<fixed*180/M_PI<<"\n";
  if(!(old>.3*M_PI/180 && fixed<1e-9 && r.estimate))throw std::runtime_error("Curve history was not excluded from body heading");
 }
 auto straight=scenario(1,false,true);if(std::abs(straight.original-straight.filtered)>1e-12)throw std::runtime_error("Straight valid measurements changed");
 auto insufficient=scenario(1,true,false);if(insufficient.estimate)throw std::runtime_error("Insufficient straight samples accepted");
 std::cout<<"4 native heading-window invariants passed; no driving experiment or truth output was run\n";
}
