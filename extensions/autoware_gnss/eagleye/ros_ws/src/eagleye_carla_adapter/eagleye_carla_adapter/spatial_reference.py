"""Causal 3D antenna lever geometry. No simulator access or position-error fit.

Tilt initializes once from a measured NDT pose, discards its translation/yaw,
then propagates from source-stamped body IMU angular rates. This uses the same
startup orientation information as the existing NDT+Eagleye stack; it does not
use continuing NDT pose feedback. GNSS translation remains GNSS-derived.
"""
from collections import OrderedDict
import math
import numpy as np


def wrap(x):
    return math.atan2(math.sin(x), math.cos(x))


def tilt_matrix(roll, pitch):
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    return np.array([[cp, sp*sr, sp*cr], [0., cr, -sr], [-sp, cp*sr, cp*cr]])


def tilt_angles(matrix):
    return (math.atan2(matrix[2, 1], matrix[2, 2]),
            math.atan2(-matrix[2, 0], math.hypot(matrix[0, 0], matrix[1, 0])))


def quaternion_matrix(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-6:
        raise ValueError('Finite nonzero XYZW quaternion required')
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def exp_rotation(vector):
    x, y, z = vector
    angle = np.linalg.norm(vector)
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    if angle < 1e-8:
        return np.eye(3)+cross+.5*cross@cross
    return np.eye(3)+math.sin(angle)/angle*cross+(1-math.cos(angle))/angle**2*(cross@cross)


class CausalTilt:
    def __init__(self, capacity=2048, max_gap_s=.2):
        self.capacity, self.max_gap_s = capacity, max_gap_s
        self.imu, self.history = OrderedDict(), OrderedDict()
        self.rotation = None
        self.stamp = None
        self.anchor_stamp = None
        self.anchor_quaternion = None
        self.steps = 0

    def add(self, stamp, angular_rate):
        value = np.asarray(angular_rate, dtype=float)
        if stamp <= 0 or value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError('Positive stamp and finite body angular velocity required')
        if self.imu and stamp <= next(reversed(self.imu)):
            return False
        self.imu[stamp] = value
        while len(self.imu) > self.capacity:
            self.imu.popitem(last=False)
        if self.rotation is None:
            return False
        self._advance(stamp, value)
        return True

    def initialize(self, stamp, quaternion):
        if self.rotation is not None or stamp not in self.imu:
            return False
        roll, pitch = tilt_angles(quaternion_matrix(quaternion))
        self.rotation = tilt_matrix(roll, pitch)  # NDT yaw intentionally discarded.
        self.stamp = self.anchor_stamp = int(stamp)
        self.anchor_quaternion = tuple(float(x) for x in quaternion)
        self.history[stamp] = (roll, pitch)
        for t, w in self.imu.items():
            if t > stamp:
                self._advance(t, w)
        return True

    def _advance(self, stamp, rate):
        dt = (stamp-self.stamp)*1e-9
        if not 0 < dt <= self.max_gap_s:
            raise ValueError('Tilt propagation gap outside validated sensor interval')
        # Current CARLA gyro sample describes the interval ending at its header.
        # Validated against saved SO(3) pose increments; never integrate future samples.
        self.rotation = self.rotation @ exp_rotation(rate*dt)
        self.stamp = int(stamp)
        self.steps += 1
        self.history[stamp] = tilt_angles(self.rotation)
        while len(self.history) > self.capacity:
            self.history.popitem(last=False)

    def at(self, stamp):
        return self.history.get(stamp)


class SpatialReference:
    def __init__(self, lever_x, lever_y, lever_z, min_observable_speed=2.78, max_integrate_gap_s=.2):
        self.lever = np.array([lever_x, lever_y, lever_z], dtype=float)
        self.min_observable_speed = min_observable_speed
        self.max_integrate_gap_s = max_integrate_gap_s
        self.yaw = None
        self.last_stamp_ns = None
        self.last_yaw_rate = 0.

    def update(self, stamp_ns, antenna_position, antenna_velocity, body_speed, angular_rate, roll, pitch):
        position, velocity, omega = map(lambda x: np.asarray(x, dtype=float),
                                        (antenna_position, antenna_velocity, angular_rate))
        values = [*position, *velocity, body_speed, *omega, roll, pitch, *self.lever]
        if any(x.shape != (3,) for x in (position, velocity, omega)) or not np.isfinite(values).all():
            raise ValueError('Finite vectors, speed and measured tilt required')
        if stamp_ns <= 0 or (self.last_stamp_ns is not None and stamp_ns <= self.last_stamp_ns):
            raise ValueError('Strictly increasing source times required')
        tilt = tilt_matrix(roll, pitch)
        local_velocity = tilt @ (np.array([body_speed, 0., 0.])+np.cross(omega, self.lever))
        observable = (abs(body_speed) >= self.min_observable_speed and
                      np.linalg.norm(local_velocity[:2]) >= self.min_observable_speed and
                      np.linalg.norm(velocity[:2]) >= self.min_observable_speed)
        dt = None if self.last_stamp_ns is None else (stamp_ns-self.last_stamp_ns)*1e-9
        if observable:
            self.yaw = wrap(math.atan2(velocity[1], velocity[0])-math.atan2(local_velocity[1], local_velocity[0]))
            source = 'independent_doppler_wheel_gyro_3d_geometry'
        elif self.yaw is not None and dt is not None and dt <= self.max_integrate_gap_s:
            self.yaw = wrap(self.yaw+self.last_yaw_rate*dt)
            source = 'causal_gyro_propagation'
        else:
            self.yaw = None
            source = 'unobservable'
        self.last_stamp_ns = int(stamp_ns)
        self.last_yaw_rate = (math.sin(roll)*omega[1]+math.cos(roll)*omega[2])/math.cos(pitch)
        if self.yaw is None:
            return None
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]) @ tilt
        lever_map = rotation @ self.lever
        lever_velocity_map = rotation @ np.cross(omega, self.lever)
        # Virtual point has base XY and retains antenna Z, as before.
        lever_map[2] = 0.
        lever_velocity_map[2] = 0.
        return dict(position=position-lever_map, velocity=velocity-lever_velocity_map,
                    yaw=self.yaw, roll=float(roll), pitch=float(pitch), yaw_source=source,
                    observable=bool(observable), source_stamp_ns=int(stamp_ns),
                    lever_map_xy_m=lever_map[:2].tolist(),
                    lever_velocity_map_xy_mps=lever_velocity_map[:2].tolist())
