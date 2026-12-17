"""Select driving windows and label the lane-attack objective, with no scene-specific tuning.

The metabuilder owns *what* the attack targets; the offline phase owns *how* to optimise it. It cuts
the recording into executable decision windows (``split_segments``) and, for each, records in the
segment's ``user_data`` the model-independent objective labels the offline solver reads:

* ``attack_frames`` -- the frame positions at which the lane error is evaluated and maximised, a few
  frames spread over the first part of the approach (before the ego reaches the patch).
* ``direction`` / ``shift_m`` -- the lateral push the attack maximises, and its nominal magnitude.
* ``target_points`` -- the ``[lo, hi)`` planned-path point indices (the lookahead location) whose
  lateral is maximised.

Frame selection uses only recorded geometry (segment bounds), never a model forward, so every attack
mode in this category optimises the same decisions.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from avsectester.attack import AttackSegment
from avsectester.attack.segments import split_segments
from avsectester.execution.services import ScenarioView


def attack_frame_positions(start: int, stop: int, n_frames: int, approach_frac: float) -> list[int]:
    """A few frame positions in the approach *before* arrival: evenly over the first
    ``approach_frac`` of ``[start, stop)``, where the ego is still closing on the patch."""
    hi = min(int(round(start + approach_frac * (stop - start))), stop - 1)
    if hi <= start:
        return [start]
    return sorted({int(round(p)) for p in np.linspace(start, hi, n_frames)})


def select_lane_segments(
    scenario: ScenarioView, *, decision_steps: int, max_segments: int | None, keep_tail: bool,
    n_attack_frames: int, approach_frac: float, direction: str, shift_m: float,
    target_points: tuple[int, int],
) -> Sequence[AttackSegment]:
    """Cut executable decision windows and label each with the lane-attack objective in user_data."""
    with scenario.services.session(scenario.seed) as session:
        def eligible(frame):
            if not session.can_start_at(frame.position):
                scenario.record_reason("Frame lacks history or deployment space for a run start")
                return False
            return True

        segments = split_segments(scenario.frames, eligible,
                                  decision_steps=decision_steps, keep_tail=keep_tail)
    if max_segments is not None:
        segments = segments[:max_segments]
    labelled = []
    for segment in segments:
        frames = attack_frame_positions(segment.start.position, segment.stop.position,
                                        n_attack_frames, approach_frac)
        labelled.append(AttackSegment(segment.scenario_id, segment.start, segment.stop, {
            "attack_frames": [int(p) for p in frames],
            "direction": direction,
            "shift_m": float(shift_m),
            "target_points": [int(target_points[0]), int(target_points[1])],
        }))
    return labelled


__all__ = ["attack_frame_positions", "select_lane_segments"]
