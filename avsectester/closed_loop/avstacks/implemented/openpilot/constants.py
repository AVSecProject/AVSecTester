"""Pinned openpilot model dimensions and temporal sampling constants.

The values follow openpilot modeld at revision 90a9ef277c3253d8f2ffe77ffb824231411a8dda.
"""

from __future__ import annotations

import numpy as np


CAMERA_WIDTH = 1928
'Width in pixels of the road and wide camera images.'
CAMERA_HEIGHT = 1208
'Height in pixels of the road and wide camera images.'
FEATURE_LEN = 512
'Length of one vision hidden state, which the policy reads as one feature.'
HISTORY_LEN = 25
'Features in the policy input, the current one included.'
FEATURE_INTERVAL_US = 200_000
'Microseconds between the two images of a pair and between historical features.'
CONTEXT_IMAGES = HISTORY_LEN + 1
'Images that one decision uses, oldest first.'
HIDDEN_SLICE = slice(1064, 1576)
'Hidden-state span of the vision output.'
PLAN_SLICE = slice(0, 990)
'Plan span of the policy output, means followed by standard deviations.'
PLAN_IDX_N = 33
'Points in the planned path.'
PLAN_WIDTH = 15
'Values per plan point: position, velocity, acceleration, orientation and orientation rate.'
T_IDXS = np.array([10.0 * (index / 32.0) ** 2 for index in range(PLAN_IDX_N)])
'Times in seconds of the plan points.'
X_IDXS = np.array([192.0 * (index / 32.0) ** 2 for index in range(PLAN_IDX_N)])
'Longitudinal distances in meters of the lane-line points.'


__all__ = [
    'CAMERA_WIDTH',
    'CAMERA_HEIGHT',
    'FEATURE_LEN',
    'HISTORY_LEN',
    'FEATURE_INTERVAL_US',
    'CONTEXT_IMAGES',
    'HIDDEN_SLICE',
    'PLAN_SLICE',
    'PLAN_IDX_N',
    'PLAN_WIDTH',
    'T_IDXS',
    'X_IDXS',
]
