"""Explicit estimated-attitude rigid-point conversion and startup-only plausibility guard."""
import math
import numpy as np


def antenna_to_base(position, quaternion_xyzw, covariance, lever_base):
    p=np.asarray(position,dtype=float);q=np.asarray(quaternion_xyzw,dtype=float)
    c=np.asarray(covariance,dtype=float).reshape(6,6);lever=np.asarray(lever_base,dtype=float)
    if p.shape!=(3,) or q.shape!=(4,) or lever.shape!=(3,):raise ValueError('Invalid pose/lever shape')
    if not all(np.isfinite(x).all() for x in (p,q,c,lever)):raise ValueError('Nonfinite pose/covariance/lever')
    norm=np.linalg.norm(q)
    if abs(norm-1)>.01:raise ValueError('Quaternion is not normalized')
    if not np.allclose(c,c.T,rtol=0,atol=1e-9) or np.linalg.eigvalsh(c).min() < -1e-9:
        raise ValueError('Covariance is not symmetric positive semidefinite')
    x,y,z,w=q/norm
    rotation=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                       [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                       [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    r=rotation@lever
    skew=np.array([[0,-r[2],r[1]],[r[2],0,-r[0]],[-r[1],r[0],0]])
    jacobian=np.eye(6);jacobian[:3,3:]=skew
    return p-r,jacobian@c@jacobian.T


class StartupPoseGuard:
    """Agreement/continuity checks only during first five source-time seconds.

    Raw GNSS is a same-frame antenna-position reference, not truth. After expiry,
    even large finite position steps pass: this is not a driving-time defense.
    """
    def __init__(self, window_s=5.0, max_gnss_age_s=.25,
                 max_gnss_difference_m=10.0, max_step_m=2.0):
        self.window_s=window_s;self.max_gnss_age_s=max_gnss_age_s
        self.max_gnss_difference_m=max_gnss_difference_m;self.max_step_m=max_step_m
        self.first=None;self.last_position=None;self.expired=False

    def accept(self, stamp_s, position, gnss_stamp_s=None, gnss_position=None):
        p=np.asarray(position,dtype=float)
        if not math.isfinite(stamp_s) or not np.isfinite(p).all():return False,'invalid_pose'
        if self.first is None:self.first=stamp_s
        if stamp_s-self.first>=self.window_s:self.expired=True
        if self.expired:return True,'startup_window_expired'
        if gnss_stamp_s is None or gnss_position is None:return False,'startup_gnss_missing'
        if not 0<=stamp_s-gnss_stamp_s<=self.max_gnss_age_s:return False,'startup_gnss_age'
        reference=np.asarray(gnss_position,dtype=float)
        if not np.isfinite(reference).all():return False,'startup_gnss_invalid'
        if np.linalg.norm(p-reference)>self.max_gnss_difference_m:return False,'startup_gnss_disagreement'
        if self.last_position is not None and np.linalg.norm(p-self.last_position)>self.max_step_m:
            return False,'startup_position_jump'
        self.last_position=p.copy()
        return True,'startup_valid'
