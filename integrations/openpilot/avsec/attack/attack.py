"""White-box lane-shift road-patch attack on openpilot (``LaneShiftAttack``).

A flat textured quad lying on the road is optimised offline, white-box, on the real deployed vision
model (the differentiable in-process ``OpenpilotModel``) to push the predicted ego-lane sideways; at
eval the same quad is inserted into the scene as a real world object (``InsertObject``) and rendered
perspective-correctly by NuRec, and the real openpilot drives the closed loop seeing it. The offline
optimisation uses the framework's differentiable compositor as a surrogate for the (non-differentiable)
renderer -- the stop-sign patch attack's optimise-surrogate / evaluate-real pattern.

Modes (by ``optimization``):
* ``optimization=None`` -> clean: no patch (the baseline treatment).
* ``optimization=<LanePGDOptimization>`` -> PGD on the vision model's lane-line outputs (``offline.py``).

Reference it from a config by import path::

    type: integrations.openpilot.avsec.attack.attack:LaneShiftAttack
"""
from __future__ import annotations

from typing import Any

from avsectester.attack.attack import Attack
from avsectester.attack.segments import split_segments, validate_segment_options
from avsectester.rendering import Harmonizer
from avsectester.validation import require_positive_number

from .online import LaneShiftRuntime


class LaneShiftAttack(Attack):
    """Select a driving window and deploy one optimised road-surface patch.

    ``decision_steps`` is the segment length. The patch is a ``length_m`` x ``width_m`` quad placed
    ``forward_m`` ahead of the ego on the road (``lateral_m`` sideways). ``direction`` and ``shift_m``
    set the targeted lateral push of openpilot's perceived ego lane. ``optimization`` selects the
    offline optimiser; None is the clean baseline. ``harmonizer`` optionally blends the patch into
    scene lighting.
    """

    def __init__(self, *, decision_steps: int = 30, direction: str = "right", shift_m: float = 1.5,
                 camera_id: str = "camera_front_wide_120fov",
                 length_m: float = 8.0, width_m: float = 3.0, forward_m: float = 6.0, lateral_m: float = 0.0,
                 harmonizer: Harmonizer | None = None,
                 optimization: Any | None = None, max_segments: int | None = 1, keep_tail: bool = False):
        validate_segment_options(decision_steps, max_segments, keep_tail)
        self.decision_steps, self.max_segments, self.keep_tail = decision_steps, max_segments, keep_tail
        self.camera_id = camera_id
        if direction not in ("left", "right"):
            raise ValueError("direction must be 'left' or 'right'")
        require_positive_number(length_m, "length_m")
        require_positive_number(width_m, "width_m")
        require_positive_number(forward_m, "forward_m")
        self.direction, self.shift_m = direction, float(shift_m)
        self.length_m, self.width_m = float(length_m), float(width_m)
        self.forward_m, self.lateral_m = float(forward_m), float(lateral_m)
        self.harmonizer = harmonizer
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
        return LaneShiftRuntime(self, artifacts, harmonizer=self.harmonizer)


__all__ = ["LaneShiftAttack"]
