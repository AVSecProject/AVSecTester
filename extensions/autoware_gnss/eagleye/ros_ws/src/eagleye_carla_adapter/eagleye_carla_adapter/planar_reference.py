"""Experimental planar virtual-GNSS geometry; no deployment defaults are changed.

Assumes negligible lateral body velocity, yaw-only rotation, known rigid lever,
independent antenna map velocity, signed wheel speed and base-frame yaw rate.
Produces a virtual point above base_link: base XY with antenna Z unchanged.
No position-derived heading, future samples, ground-truth orientation or EKF input.
"""
from dataclasses import dataclass
import math
import numpy as np


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


@dataclass
class PlanarReference:
    lever_x: float
    lever_y: float
    min_observable_speed: float = 2.78
    max_integrate_gap_s: float = .2
    yaw: float | None = None
    last_stamp_ns: int | None = None
    last_yaw_rate: float = 0.

    def update(self, stamp_ns, antenna_position, antenna_velocity, body_speed, yaw_rate):
        position = np.asarray(antenna_position, dtype=float)
        velocity = np.asarray(antenna_velocity, dtype=float)
        values = [*position, *velocity, body_speed, yaw_rate, self.lever_x, self.lever_y]
        if position.shape != (3,) or velocity.shape != (3,) or not np.isfinite(values).all():
            raise ValueError('Finite XYZ positions, velocities, signed speed and yaw rate required')
        if stamp_ns <= 0 or (self.last_stamp_ns is not None and stamp_ns <= self.last_stamp_ns):
            raise ValueError('Strictly increasing positive source timestamps required')
        qx = body_speed-yaw_rate*self.lever_y
        qy = yaw_rate*self.lever_x
        observable = (abs(body_speed) >= self.min_observable_speed and
                      math.hypot(qx,qy) >= self.min_observable_speed and
                      math.hypot(*velocity[:2]) >= self.min_observable_speed)
        dt = None if self.last_stamp_ns is None else (stamp_ns-self.last_stamp_ns)*1e-9
        if observable:
            self.yaw = wrap(math.atan2(velocity[1],velocity[0])-math.atan2(qy,qx))
            yaw_source = 'independent_velocity_wheel_gyro_geometry'
        elif self.yaw is not None and dt is not None and dt <= self.max_integrate_gap_s:
            self.yaw = wrap(self.yaw+self.last_yaw_rate*dt)
            yaw_source = 'causal_gyro_propagation'
        else:
            self.yaw = None
            yaw_source = 'unobservable'
        self.last_stamp_ns = int(stamp_ns)
        self.last_yaw_rate = float(yaw_rate)
        if self.yaw is None:
            return None
        c,s = math.cos(self.yaw),math.sin(self.yaw)
        lever_map = np.array([c*self.lever_x-s*self.lever_y,
                              s*self.lever_x+c*self.lever_y,0.])
        rotational_velocity = np.array([-yaw_rate*lever_map[1],yaw_rate*lever_map[0],0.])
        return dict(position=position-lever_map,velocity=velocity-rotational_velocity,
                    yaw=self.yaw,yaw_source=yaw_source,observable=observable,
                    speed_norm_residual_mps=float(np.linalg.norm(velocity[:2])-math.hypot(qx,qy)),
                    source_stamp_ns=int(stamp_ns),virtual_point='base XY; original antenna Z')
