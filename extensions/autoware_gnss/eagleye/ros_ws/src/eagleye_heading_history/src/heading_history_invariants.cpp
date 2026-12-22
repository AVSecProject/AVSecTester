#include "heading_history.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
static void require(bool value,const char* why){if(!value)throw std::runtime_error(why);}
struct Fixture {
  HeadingInterpolateParameter p{};
  HeadingInterpolateStatus s{};
  sensor_msgs::msg::Imu imu;
  geometry_msgs::msg::TwistStamped speed;
  eagleye_msgs::msg::YawrateOffset stop,bias;
  eagleye_msgs::msg::Heading heading,out;
  eagleye_msgs::msg::SlipAngle slip;
  Fixture(){p.imu_rate=20.;p.stop_judgment_threshold=.01;p.sync_search_period=2.;p.proc_noise=.0005;speed.twist.linear.x=4.;imu.angular_velocity.z=.1;heading.variance=.01;}
  static void stamp(builtin_interfaces::msg::Time& h,long long ns){h.sec=ns/1000000000LL;h.nanosec=ns%1000000000LL;}
  void step(int frame,int anchor,double angle,bool legacy=false){
    stamp(imu.header.stamp,1000000000LL+50000000LL*frame);
    heading.status.estimate_status=anchor>=0;heading.status.enabled_status=anchor>=0;
    if(anchor>=0){stamp(heading.header.stamp,1000000000LL+50000000LL*anchor);heading.heading_angle=angle;}
    if(legacy)heading_interpolate_estimate(imu,speed,stop,bias,heading,slip,p,&s,&out);
    else heading_interpolate_consistent(imu,speed,stop,bias,heading,slip,p,&s,&out);
  }
};
int main(){
  Fixture f,old;
  for(auto x:{&f,&old}){
    const bool legacy=x==&old;
    x->step(0,-1,0.,legacy);x->step(1,0,3.,legacy);x->step(2,1,3.005,legacy);
  }
  require(std::abs(old.out.heading_angle-3.01)>2.9,"Legacy startup discontinuity not reproduced");
  require(std::abs(f.out.heading_angle-3.01)<1e-12,"Second anchor mixed coordinate origins");
  require(std::abs(f.s.provisional_heading_angle_buffer.front()-3.)<1e-12,"Old relative history was retained");
  Fixture delayed;
  for(int i=0;i<4;++i)delayed.step(i,-1,0.);
  delayed.step(4,1,2.);
  require(std::abs(delayed.out.heading_angle-2.015)<1e-12,"Delayed first anchor lost causal gyro motion");
  Fixture equivalent;
  equivalent.step(0,0,3.);
  for(int i=1;i<=120;++i){
    const double truth=3.+.005*i;
    equivalent.step(i,i,truth+(i%2?2*M_PI:-2*M_PI));
    require(std::abs(equivalent.out.heading_angle-truth)<1e-10,"Equivalent-angle anchor introduced a full turn");
  }
  Fixture crossing;crossing.imu.angular_velocity.z=.3;crossing.step(0,0,6.27);
  for(int i=1;i<=60;++i){const double truth=6.27+.015*i;crossing.step(i,i,std::fmod(truth,2*M_PI));require(std::abs(crossing.out.heading_angle-truth)<1e-10,"Physical 2pi crossing lost continuity");}
  Fixture missing;missing.step(100,0,2.);
  require(!missing.out.status.enabled_status && missing.s.heading_estimate_status_count==0,"Unmatched first anchor was accepted");
  missing.step(101,101,2.);require(missing.out.status.enabled_status,"Did not recover on next valid anchor");
  Fixture pure;pure.step(0,0,1.);
  for(int i=1;i<=15;++i)pure.step(i,-1,0.);
  require(std::abs(pure.out.heading_angle-1.075)<1e-12,"Gyro-only propagation changed");
  Fixture stationary;stationary.speed.twist.linear.x=0.;stationary.step(0,0,2.);
  for(int i=1;i<=10;++i)stationary.step(i,-1,0.);
  require(std::abs(stationary.out.heading_angle-2.)<1e-12,"Stationary heading drifted");
  std::cout<<"PASS:8 heading-history invariants (legacy jump, whole history, delayed anchor, equivalent turns, crossing, missing anchor, gyro, stationary)\n";
}
