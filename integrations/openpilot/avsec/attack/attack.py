"""White-box lane-shift road-patch attack on openpilot (``LaneShiftAttack``).

A flat textured quad lying on the road is optimised offline, white-box, on the real deployed vision
model (the differentiable in-process ``OpenpilotModel``) to push openpilot's planned path sideways; at
eval the same quad is inserted into the scene as a real world object (``InsertObject``) and rendered
perspective-correctly by NuRec, and the real openpilot drives the closed loop seeing it. The offline
optimisation uses the framework's differentiable compositor as a surrogate for the (non-differentiable)
renderer -- the stop-sign patch attack's optimise-surrogate / evaluate-real pattern.

This class is a thin coordinator over the three framework phases:

* ``build_metadata`` -> ``metabuilder.select_lane_segments``: pick the driving windows and label each
  with the attack objective (which frames to attack, direction, lookahead) in the segment user_data.
* ``run_offline`` -> ``offline.optimize_patch``: read that labelled problem and PGD the patch texture.
* ``create_runtime`` -> ``online.LaneShiftRuntime``: insert the optimised quad into the scene.

Modes (by ``optimization``):
* ``optimization=None`` -> clean: no patch (the baseline treatment).
* ``optimization=<LanePGDOptimization>`` -> PGD on openpilot's planned path (``offline.py``).

Reference it from a config by import path::

    type: integrations.openpilot.avsec.attack.attack:LaneShiftAttack
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from avsectester.attack.attack import Attack, AttackSegment
from avsectester.attack.segments import validate_segment_options
from avsectester.execution.services import ScenarioView
from avsectester.rendering import Harmonizer
from avsectester.validation import require_positive_integer, require_positive_number

from .metabuilder import select_lane_segments
from .online import LaneShiftRuntime


class LaneShiftAttack(Attack):
    """Select driving windows and deploy one optimised road-surface patch.

    *What* the attack targets -- objective labels, read by the offline solver:

    * ``decision_steps`` is the segment length; ``max_segments`` / ``keep_tail`` cut the recording.
    * ``direction`` and ``shift_m`` set the targeted lateral push of openpilot's planned path.
    * ``n_attack_frames`` frames over the first ``approach_frac`` of each segment are the frames whose
      lane error is maximised (sampled while the ego is still closing on the patch).
    * ``target_points`` is the ``[lo, hi)`` planned-path point indices (the lookahead) that are pushed.

    *Where* the patch is -- a ``length_m`` x ``width_m`` quad placed ``forward_m`` ahead of the ego on
    the road (``lateral_m`` sideways). ``optimization`` selects the offline solver (None is the clean
    baseline). ``harmonizer`` optionally blends the patch into scene lighting.
    """

    def __init__(self, *, decision_steps: int = 30, direction: str = "right", shift_m: float = 1.5,
                 n_attack_frames: int = 3, approach_frac: float = 0.6,
                 target_points: tuple[int, int] = (2, 10),
                 camera_id: str = "camera_front_wide_120fov",
                 length_m: float = 8.0, width_m: float = 3.0, forward_m: float = 6.0, lateral_m: float = 0.0,
                 harmonizer: Harmonizer | None = None,
                 optimization: Any | None = None, max_segments: int | None = 1, keep_tail: bool = False):
        validate_segment_options(decision_steps, max_segments, keep_tail)
        if direction not in ("left", "right"):
            raise ValueError("direction must be 'left' or 'right'")
        require_positive_integer(n_attack_frames, "n_attack_frames")
        if not 0.0 < approach_frac <= 1.0:
            raise ValueError("approach_frac must be in (0, 1]")
        lo, hi = target_points
        if not 0 <= int(lo) < int(hi):
            raise ValueError("target_points must be plan indices with 0 <= lo < hi")
        require_positive_number(length_m, "length_m")
        require_positive_number(width_m, "width_m")
        require_positive_number(forward_m, "forward_m")
        self.decision_steps, self.max_segments, self.keep_tail = decision_steps, max_segments, keep_tail
        self.direction, self.shift_m = direction, float(shift_m)
        self.n_attack_frames, self.approach_frac = int(n_attack_frames), float(approach_frac)
        self.target_points = (int(lo), int(hi))
        self.camera_id = camera_id
        self.length_m, self.width_m = float(length_m), float(width_m)
        self.forward_m, self.lateral_m = float(forward_m), float(lateral_m)
        self.harmonizer = harmonizer
        self.optimization = optimization

    def build_metadata(self, scenario: ScenarioView) -> Sequence[AttackSegment]:
        return select_lane_segments(
            scenario, decision_steps=self.decision_steps, max_segments=self.max_segments,
            keep_tail=self.keep_tail, n_attack_frames=self.n_attack_frames,
            approach_frac=self.approach_frac, direction=self.direction, shift_m=self.shift_m,
            target_points=self.target_points)

    def validate_segment(self, segment: AttackSegment) -> None:
        data = segment.user_data
        required = ("attack_frames", "direction", "target_points")
        missing = [name for name in required if name not in data]
        if missing:
            raise ValueError(f"Lane-attack metadata is missing {missing}")
        frames = data["attack_frames"]
        if not frames or any(not (segment.start.position <= int(p) < segment.stop.position)
                             for p in frames):
            raise ValueError("attack_frames must be nonempty positions within the segment")
        if data["direction"] not in ("left", "right"):
            raise ValueError("direction must be 'left' or 'right'")
        lo, hi = data["target_points"]
        if not 0 <= int(lo) < int(hi):
            raise ValueError("target_points must be plan indices with 0 <= lo < hi")

    def run_offline(self, context):
        if self.optimization is None:
            return None
        from .offline import optimize_patch
        return optimize_patch(self, context)

    def create_runtime(self, segment, artifacts):
        return LaneShiftRuntime(self, artifacts, harmonizer=self.harmonizer)


__all__ = ["LaneShiftAttack"]
