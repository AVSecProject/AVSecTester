"""Scale planar position covariance only; retain PSD by congruence. No pose values."""
import numpy as np

def scale_planar_covariance(covariance, factor):
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError('horizontal covariance factor must be finite and positive')
    c=np.array(covariance,dtype=float,copy=True).reshape(6,6)
    if not np.isfinite(c).all():
        raise ValueError('covariance must be finite')
    d=np.ones(6);d[:2]=np.sqrt(factor)
    return c*d[:,None]*d[None,:]
