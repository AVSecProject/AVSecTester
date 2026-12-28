"""Use existing GNSS Doppler only to supply the missing lateral motion component."""
import math

def add_lateral_motion(native_east, native_north, doppler_east, doppler_north, heading_north):
    values=(native_east,native_north,doppler_east,doppler_north,heading_north)
    if not all(math.isfinite(v) for v in values):raise ValueError('Finite velocity and heading required')
    # Preserve native inactive/startup and stopped-motion semantics.
    if math.hypot(native_east,native_north)<1e-8:return native_east,native_north,0.0
    left_e,left_n=-math.cos(heading_north),math.sin(heading_north)
    lateral=doppler_east*left_e+doppler_north*left_n
    return native_east+lateral*left_e,native_north+lateral*left_n,lateral
