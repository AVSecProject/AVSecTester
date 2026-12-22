// Deterministic buffer/time invariants only, not a localization experiment.
#include "position_interpolate_fixed.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
static void check(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
static void near(double a,double b,const char* what){check(std::abs(a-b)<1e-8,what);}
static builtin_interfaces::msg::Time stamp(double t){return static_cast<builtin_interfaces::msg::Time>(rclcpp::Time(static_cast<int64_t>(std::llround(t*1e9))));}
struct Fixture {
  PositionInterpolateStatus s{};PositionInterpolateParameter p{};
  eagleye_msgs::msg::Position absolute{},smooth{},out{};
  eagleye_msgs::msg::Height height{};sensor_msgs::msg::NavSatFix fix{};
  Fixture(){p.imu_rate=20;p.stop_judgment_threshold=.01;p.sync_search_period=2;
    absolute.ecef_base_pos.x=6378137.;absolute.status.enabled_status=true;absolute.status.estimate_status=true;
    s.number_buffer=2;s.time_last=1.05;s.imu_stamp_buffer={1.,1.05};
    s.provisional_enu_pos_x_buffer={0.,.1};s.provisional_enu_pos_y_buffer={0.,.2};s.provisional_enu_pos_z_buffer={0.,0.};
    s.provisional_enu_pos_x=.1;s.provisional_enu_pos_y=.2;}
  void anchor(double t,double x,double y){absolute.header.stamp=stamp(t);absolute.enu_pos.x=x;absolute.enu_pos.y=y;}
  void call(double t,double vx=2.,double vy=4.){geometry_msgs::msg::Vector3Stamped v;v.header.stamp=stamp(t);v.vector.x=vx;v.vector.y=vy;out.header=v.header;
    position_interpolate_estimate_initialized(absolute,v,smooth,height,p,&s,&out,&fix);}
};
int main(){
  // 1: delayed first anchor preserves displacement since measurement time.
  Fixture f;f.anchor(1.05,100.,200.);f.call(1.1);
  check(f.out.status.enabled_status,"first matched anchor enables output");near(f.out.enu_pos.x,100.1,"first50ms forward displacement");near(f.out.enu_pos.y,200.2,"first50ms lateral displacement");
  near(f.s.provisional_enu_pos_x_buffer[0],99.9,"entire history translated");near(f.s.provisional_enu_pos_x_buffer[1],100.,"matched history equals absolute");
  // 2: a repeated cached anchor must not reset or freeze ongoing integration.
  f.call(1.15);near(f.out.enu_pos.x,100.2,"cached first anchor retains motion");check(f.s.position_estimate_status_count==1,"cached anchor not recounted");
  // 3: next delayed correction must not add the map origin again.
  f.anchor(1.1,100.1,200.2);f.call(1.2);near(f.out.enu_pos.x,100.3,"second anchor avoids double translation");near(f.out.enu_pos.y,200.6,"second anchor Y");
  // 4: unmatched first anchor stays uninitialized; a later valid one can initialize.
  Fixture missing;missing.anchor(.5,100.,200.);missing.call(1.1);check(!missing.out.status.enabled_status,"unmatched first anchor disabled");check(!missing.s.position_estimate_start_status,"no premature start");check(missing.s.position_estimate_status_count==0,"failed anchor not committed");near(missing.s.position_stamp_last,0.,"failed anchor not consumed");
  missing.anchor(1.1,100.,200.);missing.call(1.15);near(missing.out.enu_pos.x,100.1,"recover after missing history");
  // 5: a future first anchor retries unchanged until its own timestamp is available.
  Fixture future;future.anchor(1.2,100.,200.);future.call(1.1);check(!future.out.status.enabled_status,"future anchor deferred");future.call(1.15);check(!future.out.status.enabled_status,"future anchor remains pending");future.call(1.2);near(future.out.enu_pos.x,100.,"same future anchor eventually matches");
  // 6: stationary initialization commits once and remains stationary.
  Fixture stopped;stopped.anchor(1.05,100.,200.);stopped.call(1.1,0.,0.);near(stopped.out.enu_pos.x,100.,"stationary anchor");stopped.call(1.15,0.,0.);near(stopped.out.enu_pos.x,100.,"stationary repeated anchor");
  // 7: pre-anchor relative history accumulates even while published output is zero.
  Fixture pending;pending.absolute.status.estimate_status=false;pending.absolute.status.enabled_status=false;pending.call(1.1);pending.call(1.15);near(pending.s.provisional_enu_pos_x,.3,"relative history cumulative before anchor");near(pending.out.enu_pos.x,0.,"uninitialized output stays disabled/zero");pending.absolute.status.estimate_status=true;pending.absolute.status.enabled_status=true;pending.anchor(1.1,100.,200.);pending.call(1.2);near(pending.out.enu_pos.x,100.2,"delayed anchor uses accumulated history");
  // 8: startup translation must preserve every pairwise relative displacement.
  Fixture shape;shape.anchor(1.05,-350.,840.);shape.call(1.1);near(shape.s.provisional_enu_pos_x_buffer[1]-shape.s.provisional_enu_pos_x_buffer[0],.1,"history geometry preserved X");near(shape.s.provisional_enu_pos_y_buffer[2]-shape.s.provisional_enu_pos_y_buffer[1],.2,"history geometry preserved Y");
  std::cout<<"PASS:8 initialization/buffer/time invariant scenarios\n";
}
