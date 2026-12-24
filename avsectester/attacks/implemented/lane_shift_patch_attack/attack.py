"""Configure a lane patch placed at the pose selected for each segment."""

from __future__ import annotations

import numpy as np

from avsectester.attacks import Attack, OfflineContext
from avsectester.rendering import Harmonizer, validated_harmonizer
from avsectester.segments import ScenarioSegment, WorldPoseTarget
from avsectester.validation import (
    require_nonnegative_number, require_positive_integer, require_positive_number,
)

from .offline import LanePatchOptimization, optimize_patch
from .online import LaneShiftRuntime


class LaneShiftPatchAttack(Attack):
    """Move the openpilot path laterally with a patch at a selected world pose.

    A ``RoutePlacementSelector`` supplies a ``WorldPoseTarget`` for each segment.
    Training and deployment use that segment's pose. The artifact contains only
    the patch texture. ``lift_m`` raises the surface above the selected road pose.
    ``shift_m`` is the lateral displacement, relative to the plan without the patch,
    that training seeks at the plan points selected by ``target_points``.
    """

    target_type = WorldPoseTarget

    def __init__(
        self, *, direction: str = "right", shift_m: float = 1.5,
        attack_frame_count: int = 3, approach_fraction: float = .6,
        target_points: tuple[int, int] = (2, 10), target_output: str = "plan",
        camera_id: str = "camera_front_wide_120fov",
        length_m: float = 8., width_m: float = 3., lift_m: float = .03,
        drift_offsets_m: tuple[float, ...] = (0.,),
        harmonizer: Harmonizer | None = None,
        optimization: LanePatchOptimization | None = None,
    ) -> None:
        if direction not in {"left", "right"}:
            raise ValueError("direction must be left or right")
        require_positive_number(shift_m, "shift_m")
        require_positive_integer(attack_frame_count, "attack_frame_count")
        if not 0 < approach_fraction <= 1:
            raise ValueError("approach_fraction must be in (0, 1]")
        if (len(target_points) != 2 or any(isinstance(value, bool) or not isinstance(value, int)
                                           for value in target_points)
                or not 0 <= target_points[0] < target_points[1] <= 33):
            raise ValueError("target_points must select indices within the 33 point plan")
        if target_output not in {"plan", "lane"}:
            raise ValueError("target_output must be 'plan' or 'lane'")
        if not isinstance(camera_id, str) or not camera_id:
            raise ValueError("camera_id must be a nonempty string")
        require_positive_number(length_m, "length_m")
        require_positive_number(width_m, "width_m")
        require_nonnegative_number(lift_m, "lift_m")
        drift_offsets_m = tuple(float(value) for value in drift_offsets_m)
        if not drift_offsets_m or any(not np.isfinite(value) for value in drift_offsets_m):
            raise ValueError("drift_offsets_m must be a nonempty tuple of finite offsets")
        if optimization is not None and not isinstance(optimization, LanePatchOptimization):
            raise TypeError("optimization must be LanePatchOptimization or None")
        self.direction = direction
        self.shift_m = float(shift_m)
        self.attack_frame_count = attack_frame_count
        self.approach_fraction = float(approach_fraction)
        self.target_points = tuple(target_points)
        self.target_output = target_output
        self.camera_id = camera_id
        self.length_m = float(length_m)
        self.width_m = float(width_m)
        self.lift_m = float(lift_m)
        self.drift_offsets_m = drift_offsets_m
        self.harmonizer = validated_harmonizer(harmonizer, "object")
        self.optimization = optimization

    def patch_pose(self, segment: ScenarioSegment) -> np.ndarray:
        """Return this segment's selected patch pose with the configured lift."""
        if not isinstance(segment.target, WorldPoseTarget):
            raise TypeError("LaneShiftPatchAttack requires a WorldPoseTarget")
        pose = np.asarray(segment.target.world_from_object, dtype=float).copy()
        pose[2, 3] += self.lift_m
        return pose

    def run_offline(self, context: OfflineContext) -> dict[str, np.ndarray] | None:
        """Optimize one texture across all supplied training segments."""
        if self.optimization is None:
            return None
        return optimize_patch(self, context)

    def create_runtime(
        self, segment: ScenarioSegment, artifacts: object, scenario_map: object,
    ) -> LaneShiftRuntime:
        """Deploy the texture at this segment's selected pose."""
        return LaneShiftRuntime(self, segment, artifacts)


__all__ = ["LaneShiftPatchAttack"]
