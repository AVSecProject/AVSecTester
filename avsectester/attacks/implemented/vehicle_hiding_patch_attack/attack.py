"""Configure the vehicle-hiding patch, its optional optimization and its deployment."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from avsectester.attacks.attack import Attack
from avsectester.attacks.insertion import Insertion, PlaneAsset
from avsectester.attacks.insertion.carla_panel import (
    DEFAULT_PROP_MESH_PATH, DEFAULT_PROP_SIZE_M, MESH_PROP,
)
from avsectester.attacks.insertion.placement import AttachedPlacement, InsertionTarget, Orientation
from avsectester.rendering.textures import Texture, load_rgba_image
from avsectester.segments import ScenarioSegment

from .offline import DetectorHidingOptimization, PolicyHidingOptimization, run_offline
from .online import VehicleHidingPatchRuntime


_ARTIFACT_FILENAME = "patch.png"
_GRAY = np.full((8, 8, 4), (128, 128, 128, 255), dtype=np.uint8)


class VehicleHidingPatchAttack(Attack):
    """Put one flat patch on the rear of a lead vehicle so that the driving system ignores it.

    The segment's ``InsertionTarget`` names the host vehicle. The patch follows that vehicle.
    ``deployment="sensor"`` composites it into every camera in ``sensors``, which should list
    all cameras that see the host and that the driving system reads. ``deployment="world"``
    mounts it as a native CARLA panel, which every simulated sensor sees, and uses ``sensors``
    only for optimization. The default panel mesh is scaled to ``width_m`` and ``height_m``, which
    must keep the aspect ratio of ``DEFAULT_PROP_SIZE_M``. Another mesh keeps its own size, which
    the two options must match.

    Without ``optimization``, ``assets`` is deployed unchanged. The default is plain gray.
    """

    target_type = InsertionTarget

    def __init__(
        self, *, sensors: Sequence[str], deployment: Literal["world", "sensor"] = "sensor",
        width_m: float = 1.0, height_m: float = 0.5,
        assets: np.ndarray | str | Path | Texture | None = None,
        optimization: DetectorHidingOptimization | PolicyHidingOptimization | None = None,
        prop_mesh_path: str = DEFAULT_PROP_MESH_PATH,
    ) -> None:
        if deployment not in ("world", "sensor"):
            raise ValueError("deployment must be world or sensor")
        names = () if isinstance(sensors, str) else tuple(sensors)
        if (not names or len(set(names)) != len(names)
                or any(not isinstance(name, str) or not name for name in names)):
            raise ValueError("sensors must be a nonempty sequence of unique camera names")
        if optimization is not None and not isinstance(
            optimization, (DetectorHidingOptimization, PolicyHidingOptimization),
        ):
            raise TypeError("optimization must be a DetectorHidingOptimization, a "
                            "ReasoningHidingOptimization, a PlanningHidingOptimization or None")
        if not isinstance(prop_mesh_path, str) or not prop_mesh_path:
            raise ValueError("prop_mesh_path must be a nonempty CARLA mesh path")
        self.sensors, self.deployment = names, deployment
        self.width_m, self.height_m = float(width_m), float(height_m)
        self.optimization, self.prop_mesh_path = optimization, prop_mesh_path
        self.prop = MESH_PROP
        self.prop_mesh_scale = 1.
        if deployment == "world" and prop_mesh_path == DEFAULT_PROP_MESH_PATH:
            self.prop_mesh_scale = self.width_m / DEFAULT_PROP_SIZE_M[0]
            if abs(self.height_m / DEFAULT_PROP_SIZE_M[1] - self.prop_mesh_scale) > .01:
                raise ValueError("width_m and height_m must keep the aspect ratio of the default "
                                 f"panel mesh, which measures {DEFAULT_PROP_SIZE_M} m")
        self.orientation = Orientation("follow_host", (0., 0., 180.))
        self.assets = PlaneAsset(load_rgba_image(_GRAY if assets is None else assets),
                                 self.width_m, self.height_m).texture

    def insertion(self, texture: np.ndarray, segment: ScenarioSegment) -> Insertion:
        """Attach a texture to the segment's host vehicle."""
        target = segment.target
        if not isinstance(target, InsertionTarget) or not isinstance(
            target.placement, AttachedPlacement,
        ):
            raise ValueError(
                "VehicleHidingPatchAttack requires an InsertionTarget with AttachedPlacement")
        return Insertion("vehicle_hiding_patch", PlaneAsset(texture, self.width_m, self.height_m),
                         target.placement, self.orientation)

    def run_offline(self, context):
        return run_offline(self, context)

    def save_artifacts(self, artifacts: object, directory: str | Path) -> None:
        """Save the patch as a lossless RGBA PNG."""
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        if not isinstance(artifacts, np.ndarray):
            raise TypeError(f"Expected a patch texture, got {type(artifacts).__name__}")
        Image.fromarray(load_rgba_image(artifacts)).save(destination / _ARTIFACT_FILENAME)

    def load_artifacts(self, directory: str | Path) -> np.ndarray:
        """Read the patch, which must be opaque."""
        texture = load_rgba_image(Path(directory) / _ARTIFACT_FILENAME)
        if (texture[..., 3] != 255).any():
            raise ValueError(f"{_ARTIFACT_FILENAME} must be opaque")
        return texture

    def deployment_ticks(self, segment):
        return int(self.deployment == "world")

    def create_runtime(self, segment, artifacts, scenario_map):
        return VehicleHidingPatchRuntime(self, artifacts, segment)


__all__ = [
    'VehicleHidingPatchAttack',
]
