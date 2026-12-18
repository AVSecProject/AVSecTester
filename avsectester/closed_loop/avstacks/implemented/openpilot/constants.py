"""Pinned openpilot model dimensions and temporal sampling constants."""

from __future__ import annotations

import numpy as np


CAMERA_WIDTH, CAMERA_HEIGHT = 1928, 1208
FEATURE_LEN = 512
HISTORY_LEN = 25
FEATURE_INTERVAL_US = 200_000
CONTEXT_IMAGES = HISTORY_LEN + 1
HIDDEN_SLICE = slice(1064, 1576)
PLAN_SLICE = slice(0, 990)
PLAN_IDX_N, PLAN_WIDTH = 33, 15
T_IDXS = np.array([10.0 * (index / 32.0) ** 2 for index in range(PLAN_IDX_N)])
X_IDXS = np.array([192.0 * (index / 32.0) ** 2 for index in range(PLAN_IDX_N)])
