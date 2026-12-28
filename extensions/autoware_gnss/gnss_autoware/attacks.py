"""Constant position-only ROS adaptation of the legacy route-normal GNSS offset.

The fixed-route projection is retained from the user's legacy implementation.
Only public AVSecTester attack interfaces are used. No native simulator access.
"""

__all__ = ['ConstantGnssOffsetAttack', 'ConstantGnssOffsetRuntime', 'TOPIC', 'ROS_TYPE']
from copy import deepcopy
import math
from pathlib import Path
import json
import numpy as np
from avsectester.attack import Attack, AttackRuntime, AttackSegment, AVStackAttackAction, ResultSubscription
from avsectester.data_types import RosMessage
from .route import FixedRoute

TOPIC='/sensing/gnss/pose_with_covariance'
ROS_TYPE='geometry_msgs/msg/PoseWithCovarianceStamped'


class ConstantGnssOffsetAttack(Attack):
    def __init__(self, reference_route_path: str, amplitude_m: float=1.0,
                 onset_s: float=100.0, duration_s: float=15.0, direction: int=1,
                 attacker_horizontal_rms_m: float=0.0, attacker_noise_seed: int=0):
        for name, value in (
            ('amplitude_m', amplitude_m), ('onset_s', onset_s), ('duration_s', duration_s),
            ('attacker_horizontal_rms_m', attacker_horizontal_rms_m),
        ):
            if not math.isfinite(value) or value < 0 or (name == 'duration_s' and value == 0):
                raise ValueError(f'Invalid {name}: {value!r}')
        if not isinstance(attacker_noise_seed, int) or attacker_noise_seed < 0:
            raise ValueError('attacker_noise_seed must be a nonnegative integer')
        self.attacker_axis_stddev_m = attacker_horizontal_rms_m / math.sqrt(2)
        self.attacker_noise_seed = attacker_noise_seed
        if direction not in (-1,1):raise ValueError('direction must be -1 or +1')
        self.reference_route_path=str(Path(reference_route_path).resolve())
        self.amplitude_m=float(amplitude_m);self.onset_s=float(onset_s)
        self.duration_s=float(duration_s);self.direction=int(direction)
        self.route=FixedRoute(json.loads(Path(self.reference_route_path).read_text())['points'])

    def build_metadata(self,scenario):
        with scenario.services.session(scenario.seed) as session:
            if not session.can_start_at(0):
                scenario.record_reason('Constant GNSS pilot requires the scene origin');return ()
        return (AttackSegment(scenario.scenario_id,scenario.frames[0],scenario.frames[-1]),)

    def validate_segment(self,segment):
        if segment.start.position!=0:raise ValueError('Constant pilot must begin at the scene origin')
        if segment.stop.timestamp-segment.start.timestamp < self.onset_s+self.duration_s:
            raise ValueError('Segment must include the complete constant window')

    def create_runtime(self,segment,artifacts):
        self.validate_segment(segment)
        return ConstantGnssOffsetRuntime(
            self.route, self.amplitude_m, self.onset_s, self.duration_s, self.direction,
            self.attacker_axis_stddev_m, self.attacker_noise_seed,
        )


class ConstantGnssOffsetRuntime(AttackRuntime):
    subscriptions=(ResultSubscription('physical_state'),)

    def __init__(self, route, amplitude, onset, duration, direction,
                 attacker_axis_stddev_m=0.0, attacker_noise_seed=0):
        self.route=route;self.amplitude=amplitude;self.onset_ns=round(onset*1e9)
        self.duration_ns=round(duration*1e9);self.direction=direction
        self.origin_ns=None;self.offset=None;self.lateral=None;self.feedback_time=None;self.seen=set()
        self.attacker_axis_stddev_m = attacker_axis_stddev_m
        self.attacker_rng = np.random.default_rng(attacker_noise_seed)

    def setup(self,context):
        self.origin_ns=round(context.sim_time*1e9);self.seen.clear();return ()

    def step(self,context):
        state=context.physical_state
        if state is None or state.ego is None:raise ValueError('Requires declared physical-state subscription')
        error_m = None
        if self.attacker_axis_stddev_m > 0:
            error_m = self.attacker_rng.normal(0.0, self.attacker_axis_stddev_m, size=2)
            context.record_output('attacker_localization.xy_error_m', error_m)
        if self.amplitude == 0:
            return ()
        physical_position = np.asarray(state.ego.pose)[:2, 3]
        _, self.lateral, tangent = self.route.project(physical_position)
        self.offset = np.array([-tangent[1], tangent[0], 0.0]) * self.direction * self.amplitude
        if error_m is not None:
            self.offset[:2] += error_m
        self.feedback_time=float(state.t)
        return (AVStackAttackAction(TOPIC,self.transform),)

    def transform(self,message,context):
        stamp=message.fields['header']['stamp'];ns=int(stamp['sec'])*10**9+int(stamp['nanosec'])
        elapsed=ns-self.origin_ns
        if not self.onset_ns<=elapsed<self.onset_ns+self.duration_ns:return message
        if message.type!=ROS_TYPE or message.fields['header']['frame_id']!='map':
            raise ValueError('Expected map-frame PoseWithCovarianceStamped')
        if self.offset is None:raise RuntimeError('No causal direction snapshot available')
        fields=deepcopy(message.fields);position=fields['pose']['pose']['position']
        before=np.array([position[k] for k in ['x','y','z']],dtype=float)
        after=before+self.offset
        if not np.isfinite(after).all():raise ValueError('Non-finite GNSS position')
        for k,value in zip(['x','y','z'],after):position[k]=float(value)
        context.record_output('gnss.constant.apply',dict(mode='constant',source_stamp_ns=ns,
            elapsed_s=elapsed*1e-9,amplitude_m=self.amplitude,direction=self.direction,
            offset_xyz_m=self.offset.copy(),before_xyz_m=before,after_xyz_m=after,
            physical_feedback_time_s=self.feedback_time,physical_lateral_m=self.lateral,
            duplicate=ns in self.seen))
        self.seen.add(ns)
        return RosMessage(message.type,fields)
