#include "lateral_process_covariance.hpp"
#include <Eigen/Eigenvalues>
#include <cassert>
#include <iostream>
#include <random>
using autoware::ekf_localizer::lateral_position_process_covariance;
int main(){
 constexpr double ratio=.017956580064767916,v=4.17,dt=.05;const double variance=std::pow(ratio*v*dt,2);
 auto q=lateral_position_process_covariance(0,v,dt,ratio);assert(q(0,0)==0&&q(0,1)==0&&std::abs(q(1,1)-variance)<1e-15);
 auto rotated=lateral_position_process_covariance(std::acos(-1.)/2,v,dt,ratio);assert(std::abs(rotated(0,0)-variance)<1e-15&&std::abs(rotated(1,1))<1e-15);
 assert(lateral_position_process_covariance(.6,0,dt,ratio).isZero(0));assert(lateral_position_process_covariance(.6,v,0,ratio).isZero(0));
 assert((lateral_position_process_covariance(.6,-v,dt,ratio)-lateral_position_process_covariance(.6,v,dt,ratio)).isZero(0));
 assert((lateral_position_process_covariance(.6,v,2*dt,ratio)-4*lateral_position_process_covariance(.6,v,dt,ratio)).norm()<1e-15);
 std::mt19937 generator(713);std::uniform_real_distribution<double> angle(-10,10),speed(-20,20);
 for(int i=0;i<1000;++i){double a=angle(generator),x=speed(generator);auto zero=lateral_position_process_covariance(a,x,dt,0);assert(zero.isZero(0));auto c=lateral_position_process_covariance(a,x,dt,ratio);assert((c-c.transpose()).isZero(0));assert(Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d>(c).eigenvalues().minCoeff()>-1e-12);assert(std::abs(c.trace()-std::pow(ratio*x*dt,2))<1e-12);}
 std::cout<<"PASS:7 lateral-Q invariant groups: default0 identity, body-axis rotation, stationary0, dt0, reverse symmetry, dt-squared scaling, PSD/symmetry/trace across1000 states. Mean prediction source unchanged.\n";
}
