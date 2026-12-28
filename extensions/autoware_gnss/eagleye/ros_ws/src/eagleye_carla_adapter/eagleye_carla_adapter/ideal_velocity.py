"""Read-only CARLA snapshot observer supplying an explicitly ideal GNSS velocity.

Uses rigid-body velocity and antenna lever arm, never spoofed position values.
GNSS headers select the acquisition snapshot and preserve its exact ROS stamp.
No world.tick, actor controls, sensor spawning, or world settings are used.
"""
from collections import OrderedDict
import copy
import json
import os
from eagleye_motion_input_adapter.receiver import CausalAntennaVelocity
import threading
import time

import carla
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseWithCovarianceStamped, TwistStamped

from .kinematics import antenna_velocity_map


class IdealVelocity(Node):
    def __init__(self):
        super().__init__('eagleye_carla_ideal_velocity')
        self.host=self.declare_parameter('carla_host','127.0.0.1').value
        self.port=self.declare_parameter('carla_rpc_port',2300).value
        self.role=self.declare_parameter('ego_role_name','ego').value
        self.velocity_model=self.declare_parameter('velocity_observation_model',os.environ.get('EAGLEYE_RECEIVER_VELOCITY_MODEL','snapshot_api')).value
        if self.velocity_model not in ('snapshot_api','causal_trajectory'):raise ValueError('Unknown receiver velocity observation model')
        self.antenna_kinematics=CausalAntennaVelocity()
        self.enabled=self.declare_parameter('enable_ideal_simulated_velocity',False).value
        if not self.enabled:
            raise ValueError('Ideal simulated GNSS velocity requires explicit enable_ideal_simulated_velocity:=true')
        self.lock=threading.Lock()
        self.snapshots=OrderedDict()
        self.pending=OrderedDict()
        self.world=None
        self.callback_id=None
        self.ego_id=None
        self.offset=None
        self.last_retry=0.0
        self.client=carla.Client(self.host,self.port,2)
        self.client.set_timeout(5.0)
        self.received=self.published=self.unmatched=self.frame_count=0
        self.closed=False
        self.pub=self.create_publisher(TwistStamped,'/eagleye_adapter/independent_velocity_map',10)
        self.sub=self.create_subscription(PoseWithCovarianceStamped,'/sensing/gnss/pose_with_covariance',
                                           self.on_gnss,qos_profile_sensor_data)
        self.create_timer(.01,self.poll)
        self.create_timer(5.0,self.report)
        self.get_logger().info('OBSERVATION MODEL: ideal GNSS antenna velocity synthesized from CARLA truth; position spoofing does not alter this velocity. Read-only snapshot observer.')
        self.connect()

    def connect(self):
        self.last_retry=time.monotonic()
        try:
            world=self.client.get_world()
            actors=world.get_actors()
            egos=[a for a in actors.filter('vehicle.*') if a.attributes.get('role_name')==self.role]
            if len(egos)!=1:
                raise ValueError(f'Expected one ego role={self.role!r}, found {len(egos)}')
            ego=egos[0]
            sensors=[]
            for sensor in actors.filter('sensor.other.autoware_gnss'):
                parent=sensor.parent
                for _ in range(16):
                    if parent is None:
                        break
                    if parent.id==ego.id:
                        sensors.append(sensor)
                        break
                    parent=parent.parent
            if len(sensors)!=1:
                raise ValueError(f'Expected one GNSS antenna under ego, found {len(sensors)}')
            inverse=ego.get_transform().get_inverse_matrix()
            point=sensors[0].get_transform().location
            xyz=(point.x,point.y,point.z,1.0)
            offset=tuple(sum(inverse[i][j]*xyz[j] for j in range(4)) for i in range(3))
            self.get_logger().info(json.dumps(dict(event='EAGLEYE_OBSERVATION_FINGERPRINT',server_version=self.client.get_server_version(),client_version=self.client.get_client_version(),world_settings=str(world.get_settings()),velocity_model=self.velocity_model,ego_id=ego.id)))
            self.world=world
            self.ego_id=ego.id
            self.offset=offset
            self.callback_id=world.on_tick(self.on_snapshot)
            self.on_snapshot(world.get_snapshot())
            self.get_logger().info(json.dumps(dict(event='ideal_velocity_attached',
                carla_host=self.host,carla_port=self.port,ego_id=ego.id,gnss_id=sensors[0].id,
                antenna_offset_ego_carla_m=offset)))
        except (RuntimeError,ValueError) as error:
            self.world=None
            self.get_logger().warning(f'Waiting for own CARLA ego/antenna: {error}')

    def on_snapshot(self,snapshot):
        if self.closed:
            return
        ego=snapshot.find(self.ego_id)
        if ego is None:
            return
        rotation=ego.get_transform().get_matrix()
        offset_world=tuple(sum(rotation[i][j]*self.offset[j] for j in range(3)) for i in range(3))
        linear=ego.get_velocity()
        angular=ego.get_angular_velocity()
        velocity=antenna_velocity_map((linear.x,linear.y,linear.z),
                                      (angular.x,angular.y,angular.z),offset_world)
        # Read-only native snapshot evidence; never consumed by the localization pipeline.
        self.get_logger().info(json.dumps(dict(event='EAGLEYE_KINEMATIC_SNAPSHOT',
            t=snapshot.timestamp.elapsed_seconds, frame=snapshot.frame,
            pose=rotation, linear=[linear.x,linear.y,linear.z],
            angular_deg=[angular.x,angular.y,angular.z], lever_actor=list(self.offset))))
        antenna_position_map=(rotation[0][3]+offset_world[0],-(rotation[1][3]+offset_world[1]),rotation[2][3]+offset_world[2])
        with self.lock:
            derived,quality=self.antenna_kinematics.add(snapshot.timestamp.elapsed_seconds,antenna_position_map,velocity)
        api_velocity=velocity
        if self.velocity_model=='causal_trajectory':velocity=derived
        self.get_logger().info(json.dumps(dict(event='EAGLEYE_RECEIVER_VELOCITY',
            t=snapshot.timestamp.elapsed_seconds,frame=snapshot.frame,model=self.velocity_model,
            quality=quality if self.velocity_model=='causal_trajectory' else 'snapshot_api',derivative_quality=quality,antenna_map=antenna_position_map,api_velocity_map=api_velocity,
            output_velocity_map=velocity)))
        stamp=round(snapshot.timestamp.elapsed_seconds*1_000_000_000)
        with self.lock:
            self.snapshots[stamp]=(snapshot.frame,velocity)
            self.frame_count+=1
            while len(self.snapshots)>256:
                self.snapshots.popitem(last=False)

    def on_gnss(self,msg):
        self.received+=1
        # Only the header is read; spoofed position/orientation/covariance are not used.
        stamp=msg.header.stamp.sec*1_000_000_000+msg.header.stamp.nanosec
        self.pending[stamp]=copy.deepcopy(msg.header)
        while len(self.pending)>64:
            self.pending.popitem(last=False)
            self.unmatched+=1
        self.poll()

    def poll(self):
        if self.world is None:
            if time.monotonic()-self.last_retry>2:
                self.connect()
            return
        with self.lock:
            snapshots=dict(self.snapshots)
        if not snapshots:
            return
        for stamp,header in list(self.pending.items()):
            key=min(snapshots,key=lambda t:abs(t-stamp))
            # Only reconcile integer-nanosecond truncation/rounding of the same
            # double timestamp. Never pair adjacent 50ms acquisition frames.
            if abs(key-stamp)>1000:
                continue
            velocity=TwistStamped()
            velocity.header=header
            velocity.header.frame_id='map'
            velocity.twist.linear.x,velocity.twist.linear.y,velocity.twist.linear.z=snapshots[key][1]
            self.pub.publish(velocity)
            self.published+=1
            del self.pending[stamp]

    def report(self):
        self.get_logger().info(json.dumps(dict(event='ideal_velocity_stats',
            snapshots=self.frame_count,gnss_headers=self.received,published=self.published,
            unmatched_evicted=self.unmatched,pending=len(self.pending))))

    def destroy_node(self):
        self.closed=True
        if self.world is not None and self.callback_id is not None:
            try:
                self.world.remove_on_tick(self.callback_id)
            except RuntimeError:
                pass
        return super().destroy_node()


def main():
    rclpy.init()
    node=IdealVelocity()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
