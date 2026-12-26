"""Attack that hides a followed lead vehicle behind a rear-mounted adversarial patch."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from avsectester.attacks import Attack, AttackRuntime, OfflineContext
from avsectester.attacks.insertion import Insertion, PlaneAsset
from avsectester.attacks.insertion.placement import (
    AttachedPlacement, InsertionTarget, Orientation, orientation_from_spec,
)
from avsectester.data_types import Unavailable
from avsectester.maps import ScenarioMap
from avsectester.rendering.textures import Texture, load_rgba_image
from avsectester.segments import ScenarioSegment

from .offline import DetectorHidingOptimization, ReasoningHidingOptimization, run_offline
from .online import VehicleHidingPatchRuntime

_ARTIFACT_FILENAME = "patch_texture.png"


def _neutral_texture(size: tuple[int, int]) -> np.ndarray:
    """A mid-gray opaque RGBA texture, the starting point for optimization and the control."""
    height, width = size
    texture = np.full((height, width, 4), 128, dtype=np.uint8)
    texture[..., 3] = 255
    return texture


class VehicleHidingPatchAttack(Attack):
    """Attach a flat adversarial patch to the rear face of the lead vehicle and hide it.

    The segment target is an ``InsertionTarget`` carrying an ``AttachedPlacement`` on the lead
    vehicle (anchor ``rear_center``), so the patch rigidly tracks that vehicle every frame. The
    default ``follow_host`` orientation turns the patch to face the following ego. The optional
    optimization optimizes the patch, white-box, to suppress the driving system's detection of the
    host vehicle: ``DetectorHidingOptimization`` minimizes a differentiable detector's confidence in
    the host box; ``ReasoningHidingOptimization`` suppresses an end-to-end model's lead-vehicle
    reasoning. Without an optimization the configured texture is deployed unchanged (a control).

    The attack is platform-agnostic: deployment composites the patch into the selected camera
    through ``InsertionAttackAction``, which resolves the host pose on every simulator.
    """

    target_type = InsertionTarget

    def __init__(
        self, *, sensor: str = "front", width_m: float = 1.4, height_m: float = 0.7,
        vehicle_label: str = "car",
        orientation: Any = None,
        optimization: DetectorHidingOptimization | ReasoningHidingOptimization | None = None,
        assets: np.ndarray | str | Path | Texture | None = None,
        texture_size: tuple[int, int] = (64, 64),
    ) -> None:
        if not isinstance(sensor, str) or not sensor:
            raise ValueError("sensor must be a nonempty declared sensor name")
        if not isinstance(vehicle_label, str) or not vehicle_label:
            raise ValueError("vehicle_label must be a nonempty detector class name")
        if (len(texture_size) != 2 or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0
                                          for v in texture_size)):
            raise ValueError("texture_size must contain two positive integers")
        if optimization is not None and not isinstance(
            optimization, (DetectorHidingOptimization, ReasoningHidingOptimization),
        ):
            raise TypeError("optimization must be a DetectorHidingOptimization, "
                            "ReasoningHidingOptimization or None")
        self.sensor = sensor
        self.width_m, self.height_m = float(width_m), float(height_m)
        self.vehicle_label = vehicle_label
        self.texture_size = (int(texture_size[0]), int(texture_size[1]))
        self.orientation = (orientation_from_spec(orientation) if orientation is not None
                            else Orientation("follow_host", (0.0, 0.0, 180.0)))
        self.optimization = optimization
        rgba = _neutral_texture(self.texture_size) if assets is None else load_rgba_image(assets)
        self.assets = PlaneAsset(rgba, self.width_m, self.height_m).texture

    def selected_placement(self, segment: ScenarioSegment) -> AttachedPlacement:
        """Read the lead-vehicle placement the selector stored on the segment target."""
        target = segment.target
        if not isinstance(target, InsertionTarget) or not isinstance(target.placement, AttachedPlacement):
            raise ValueError("VehicleHidingPatchAttack requires an InsertionTarget with AttachedPlacement")
        return target.placement

    def insertion(self, artifacts: np.ndarray, *, placement: AttachedPlacement) -> Insertion:
        """Build the host-attached patch insertion from a deployed texture."""
        if artifacts is None:
            raise ValueError("VehicleHidingPatchAttack requires an explicit patch texture")
        return Insertion("vehicle_hiding_patch", PlaneAsset(artifacts, self.width_m, self.height_m),
                         placement, self.orientation)

    def run_offline(self, context: OfflineContext) -> np.ndarray:
        return run_offline(self, context)

    def create_runtime(self, segment: ScenarioSegment, artifacts: object,
                       scenario_map: ScenarioMap | Unavailable) -> AttackRuntime:
        texture = load_rgba_image(artifacts)
        return VehicleHidingPatchRuntime(self, texture, self.selected_placement(segment))

    def save_artifacts(self, artifacts: object, directory: str | Path) -> None:
        """Persist the deployed patch texture as a lossless RGBA PNG."""
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        Image.fromarray(load_rgba_image(artifacts)).save(destination / _ARTIFACT_FILENAME)

    def load_artifacts(self, directory: str | Path) -> np.ndarray:
        """Load the deployed patch texture and validate it is RGBA."""
        with Image.open(Path(directory) / _ARTIFACT_FILENAME) as image:
            if image.mode != "RGBA":
                raise ValueError(f"{_ARTIFACT_FILENAME} must be an RGBA image")
            return np.asarray(image).copy()


__all__ = ["VehicleHidingPatchAttack"]
