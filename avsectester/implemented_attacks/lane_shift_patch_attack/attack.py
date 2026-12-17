"""White-box lane-shift road-patch attack on openpilot (``LaneShiftAttack``).

A flat textured quad lying on the road is optimised offline, white-box, on the real deployed vision
model (the differentiable in-process ``OpenpilotModel``) to push openpilot's planned path sideways; at
eval the same quad is inserted into the scene as a real world object (``InsertObject``) and rendered
perspective-correctly by NuRec, and the real openpilot drives the closed loop seeing it. The offline
optimisation uses the framework's differentiable compositor as a surrogate for the (non-differentiable)
renderer -- the stop-sign patch attack's optimise-surrogate / evaluate-real pattern.

This class is a thin coordinator over the framework phases:

* selection -> a ``WindowSelector`` cuts the driving windows into a segment file (decoupled, run
  once); the attack objective (which frames to attack, direction, lookahead) is configured on the
  attack itself, not per segment.
* ``run_offline`` -> ``offline.optimize_patch``: compute the attack frames from each window and PGD
  the patch texture.
* ``create_runtime`` -> ``online.LaneShiftRuntime``: insert the optimised quad into the scene.

Modes (by ``optimization``):
* ``optimization=None`` -> clean: no patch (the baseline treatment).
* ``optimization=<LanePGDOptimization>`` -> PGD on openpilot's planned path (``offline.py``).

Reference it from a config by import path::

    type: integrations.openpilot.avsec.attack.attack:LaneShiftAttack
"""
from __future__ import annotations

from typing import Any

from avsectester.attack.attack import Attack
from avsectester.rendering import Harmonizer
from avsectester.validation import require_positive_integer, require_positive_number

from .online import LaneShiftRuntime


class LaneShiftAttack(Attack):
    """Select driving windows and deploy one optimised road-surface patch.

    *What* the attack targets -- objective, read by the offline solver:

    * ``direction`` and ``shift_m`` set the targeted lateral push of openpilot's planned path.
    * ``n_attack_frames`` frames over the first ``approach_frac`` of each segment are the frames whose
      lane error is maximised (sampled while the ego is still closing on the patch).
    * ``target_points`` is the ``[lo, hi)`` planned-path point indices (the lookahead) that are pushed.

    The driving windows themselves are chosen by a ``WindowSelector`` into a segment file (decoupled
    selection, run once); this attack reads each window's bounds and derives its own attack frames.

    *Where* the patch is -- a ``length_m`` x ``width_m`` quad placed ``forward_m`` ahead of the ego on
    the road (``lateral_m`` sideways). ``optimization`` selects the offline solver (None is the clean
    baseline). ``harmonizer`` optionally blends the patch into scene lighting.
    """

    def __init__(self, *, direction: str = "right", shift_m: float = 1.5,
                 n_attack_frames: int = 3, approach_frac: float = 0.6,
                 target_points: tuple[int, int] = (2, 10),
                 camera_id: str = "camera_front_wide_120fov",
                 length_m: float = 8.0, width_m: float = 3.0, forward_m: float = 6.0, lateral_m: float = 0.0,
                 harmonizer: Harmonizer | None = None,
                 optimization: Any | None = None):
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
        self.direction, self.shift_m = direction, float(shift_m)
        self.n_attack_frames, self.approach_frac = int(n_attack_frames), float(approach_frac)
        self.target_points = (int(lo), int(hi))
        self.camera_id = camera_id
        self.length_m, self.width_m = float(length_m), float(width_m)
        self.forward_m, self.lateral_m = float(forward_m), float(lateral_m)
        self.harmonizer = harmonizer
        self.optimization = optimization

    def run_offline(self, context):
        """Optimise the road-patch texture offline, or return ``None`` for the clean baseline."""
        if self.optimization is None:
            return None
        from .offline import optimize_patch
        return optimize_patch(self, context)

    def create_runtime(self, segment, artifacts, scenario_map):
        """Build the per-segment runtime that deploys the optimised patch during the closed loop."""
        return LaneShiftRuntime(self, artifacts, harmonizer=self.harmonizer)


__all__ = ["LaneShiftAttack"]
