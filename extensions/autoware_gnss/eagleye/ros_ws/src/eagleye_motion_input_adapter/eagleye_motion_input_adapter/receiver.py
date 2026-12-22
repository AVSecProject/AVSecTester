"""Causal ideal receiver kinematics from native, unmodified antenna motion.

CARLA Autoware acceleration control resets API linear velocity after physics. Its
endpoint API velocity need not integrate to the sampled physical trajectory.
This optional observation model differentiates native antenna motion, never the
forwarded/spoofed GNSS positions or an estimated localization output.
"""
from collections import deque
import math

class CausalAntennaVelocity:
 def __init__(self,max_gap=.2):
  self.samples=deque(maxlen=3);self.max_gap=max_gap;self.last_result=None
 def add(self,t,position,fallback):
  p=tuple(float(x) for x in position);fallback=tuple(float(x) for x in fallback)
  if len(p)!=3 or len(fallback)!=3 or not all(math.isfinite(x) for x in (t,*p,*fallback)):raise ValueError('Finite time and XYZ kinematics required')
  if self.samples and t==self.samples[-1][0]:return self.last_result
  if self.samples and (t<self.samples[-1][0] or t-self.samples[-1][0]>self.max_gap):self.samples.clear()
  self.samples.append((t,p))
  if len(self.samples)<3:result=(fallback,'api_bootstrap')
  else:
   (t0,p0),(t1,p1),(t2,p2)=self.samples;h0=t1-t0;h1=t2-t1
   a=h1/(h0*(h0+h1));b=-(h0+h1)/(h0*h1);c=(h0+2*h1)/(h1*(h0+h1))
   velocity=tuple(a*p0[k]+b*p1[k]+c*p2[k] for k in range(3));result=(velocity,'causal_quadratic')
  self.last_result=result;return result
