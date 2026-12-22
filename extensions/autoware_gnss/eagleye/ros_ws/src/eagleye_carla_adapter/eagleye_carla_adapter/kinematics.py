"""Ideal antenna velocity from native world-frame rigid-body kinematics."""
import math


def antenna_velocity_map(linear, angular_degrees, antenna_offset_world):
    values=tuple(linear)+tuple(angular_degrees)+tuple(antenna_offset_world)
    if not all(math.isfinite(v) for v in values):
        raise ValueError('Non-finite CARLA kinematics')
    wx,wy,wz=(math.radians(v) for v in angular_degrees)
    rx,ry,rz=antenna_offset_world
    vx=linear[0]+wy*rz-wz*ry
    vy=linear[1]+wz*rx-wx*rz
    vz=linear[2]+wx*ry-wy*rx
    # CARLA world XYZ -> ROS map XYZ; map translation offsets do not affect velocity.
    return float(vx),float(-vy),float(vz)
