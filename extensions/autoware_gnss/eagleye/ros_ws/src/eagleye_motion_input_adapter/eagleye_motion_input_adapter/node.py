"""Optional velocity adapter; native Eagleye continues to solve every position."""
from collections import OrderedDict
import copy,math,yaml
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Vector3Stamped
from rtklib_msgs.msg import RtklibNav
from eagleye_msgs.msg import Heading
from eagleye_carla_adapter.geodesy import ecef_to_geodetic,enu_basis
from .motion import add_lateral_motion

class MotionInput(Node):
 def __init__(self):
  super().__init__('eagleye_doppler_motion_input')
  config=self.declare_parameter('yaml_file','').value
  values=yaml.safe_load(open(config))['/**']['ros__parameters']
  self.enabled=bool(values.get('motion_input_adapter',{}).get('use_doppler_lateral',False))
  self.declare_parameter('use_doppler_lateral',self.enabled)
  self.average=bool(values.get('motion_input_adapter',{}).get('use_interval_average',False))
  self.declare_parameter('use_interval_average',self.average)
  self.previous=None
  self.groups=OrderedDict();self.done=-1;self.count=self.dropped=self.rejected=0
  self.pub=self.create_publisher(Vector3Stamped,'enu_vel_motion_input',20)
  self.instant_pub=self.create_publisher(Vector3Stamped,'enu_vel_motion_instantaneous',20)
  self.create_subscription(Vector3Stamped,'enu_vel',lambda x:self.ingest('native',x),20)
  self.create_subscription(RtklibNav,'gnss/rtklib_nav',lambda x:self.ingest('nav',x),20)
  self.create_subscription(Heading,'heading_interpolate_3rd',lambda x:self.ingest('heading',x),20)
  self.get_logger().info('MOTION INPUT: Doppler lateral='+str(self.enabled)+'; no position output or body-yaw changes')
 def ingest(self,kind,msg):
  t=msg.header.stamp.sec*1000000000+msg.header.stamp.nanosec
  if t<=self.done:return
  group=self.groups.setdefault(t,{})
  group[kind]=msg
  if len(group)==3:
   self.process(t,**group);self.done=t
   for stamp in list(self.groups):
    if stamp<=t:
     if stamp!=t:self.dropped+=1
     self.groups.pop(stamp)
  while len(self.groups)>128:self.groups.popitem(last=False);self.dropped+=1
 def process(self,t,native,nav,heading):
  out=copy.deepcopy(native);lateral=0.0
  if self.enabled and heading.status.enabled_status:
   try:
    p=nav.ecef_pos;vel=nav.ecef_vel;lat,lon,_=ecef_to_geodetic(p.x,p.y,p.z)
    enu=np.asarray(enu_basis(lat,lon))@np.array([vel.x,vel.y,vel.z])
    out.vector.x,out.vector.y,lateral=add_lateral_motion(native.vector.x,native.vector.y,float(enu[0]),float(enu[1]),heading.heading_angle)
   except ValueError as error:
    self.rejected+=1;self.get_logger().error(str(error));return
  instant=copy.deepcopy(out);self.instant_pub.publish(instant);interval_start=t
  if self.average and self.previous is not None:
   previous_t,previous=self.previous
   if 0<t-previous_t<=200000000:
    out.vector.x=.5*(previous.vector.x+out.vector.x)
    out.vector.y=.5*(previous.vector.y+out.vector.y)
    out.vector.z=.5*(previous.vector.z+out.vector.z)
    interval_start=previous_t
  self.previous=(t,instant)
  self.pub.publish(out);self.count+=1
  if self.count<=12000:self.get_logger().info('[EAGLEYE_MOTION_INPUT] t=%d nav=%d heading=%d enabled=%d average=%d interval_start=%d native_x=%.17g native_y=%.17g instant_x=%.17g instant_y=%.17g out_x=%.17g out_y=%.17g lateral=%.17g dropped=%d rejected=%d'%(t,nav.header.stamp.sec*1000000000+nav.header.stamp.nanosec,heading.header.stamp.sec*1000000000+heading.header.stamp.nanosec,self.enabled,self.average,interval_start,native.vector.x,native.vector.y,instant.vector.x,instant.vector.y,out.vector.x,out.vector.y,lateral,self.dropped,self.rejected))

def main():
 rclpy.init();node=MotionInput()
 try:rclpy.spin(node)
 finally:node.destroy_node();rclpy.shutdown()
