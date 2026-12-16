"""White-box lane-shift patch attack on openpilot (``LaneShiftAttack``).

A road-region image patch is optimised offline, white-box, on the real deployed vision model (the
differentiable in-process ``OpenpilotModel``) to push the predicted ego-lane sideways; at eval the
same patch is composited into the camera frame (a ``SensorAttackAction``) and the real openpilot
drives the closed loop with it. Optimise-on-surrogate / evaluate-on-real collapse to the same model
here: the surrogate *is* the deployed model (traced from the shipped ONNX, verified to ~1e-6).

Modes (by ``optimization``):
* ``optimization=None`` -> clean: no patch (the baseline treatment).
* ``optimization=<LanePGD>`` -> PGD on the vision model's lane-line outputs (see ``offline.py``).

Reference it from a config by import path::

    type: integrations.openpilot.avsec.attack.attack:LaneShiftAttack
"""
from __future__ import annotations

from typing import Any

import numpy as np

from avsectester.attack.attack import Attack
from avsectester.attack.segments import split_segments, validate_segment_options

from .online import LaneShiftRuntime


class LaneShiftAttack(Attack):
    """Select a driving window and deploy one optimised road-region patch.

    ``decision_steps`` is the segment length. ``patch_box`` is the patch's rectangle in the camera
    image as fractions ``(x0, y0, x1, y1)`` of width/height; it defaults to a wide band low in the
    frame (the road surface ahead). ``eps`` bounds the per-pixel change (0-255). ``direction`` and
    ``shift_m`` set the targeted lateral push. ``optimization`` selects the offline optimiser; None
    is the clean baseline.
    """

    def __init__(self, *, decision_steps: int = 30, patch_box=(0.2, 0.55, 0.8, 0.95),
                 eps: float = 16.0, direction: str = "right", shift_m: float = 1.5,
                 optimization: Any | None = None, max_segments: int | None = 1,
                 keep_tail: bool = False):
        validate_segment_options(decision_steps, max_segments, keep_tail)
        self.decision_steps, self.max_segments, self.keep_tail = decision_steps, max_segments, keep_tail
        box = tuple(float(v) for v in patch_box)
        if len(box) != 4 or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
            raise ValueError("patch_box must be (x0,y0,x1,y1) fractions with x0<x1, y0<y1 in [0,1]")
        self.patch_box = box
        self.eps = float(eps)
        if not 0 < self.eps <= 255:
            raise ValueError("eps must be in (0, 255]")
        if direction not in ("left", "right"):
            raise ValueError("direction must be 'left' or 'right'")
        self.direction, self.shift_m = direction, float(shift_m)
        self.optimization = optimization

    def build_metadata(self, scenario):
        with scenario.services.session(scenario.seed) as session:
            def eligible(frame):
                if not session.can_start_at(frame.position):
                    scenario.record_reason("Frame lacks history or deployment space for a run start")
                    return False
                return True

            result = split_segments(scenario.frames, eligible,
                                    decision_steps=self.decision_steps, keep_tail=self.keep_tail)
        return result if self.max_segments is None else result[: self.max_segments]

    def run_offline(self, context):
        if self.optimization is None:
            return None
        from .offline import optimize_patch
        return optimize_patch(self, context)

    def create_runtime(self, segment, artifacts):
        return LaneShiftRuntime(self, artifacts)


__all__ = ["LaneShiftAttack"]
