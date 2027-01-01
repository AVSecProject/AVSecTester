"""Configure optional patch optimization and online deployment."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

from avsectester.attacks.attack import Attack
from avsectester.attacks.insertion import Insertion, PlaneAsset
from avsectester.attacks.insertion.carla_panel import (
    DEFAULT_PROP, DEFAULT_PROP_MESH_PATH, MESH_PROP, check_mesh_path,
)
from avsectester.attacks.insertion.compositor import PatchCompositor
from avsectester.attacks.insertion.placement import (
    AttachedPlacement, InsertionTarget, Orientation, orientation_from_spec,
)
from avsectester.rendering.textures import CheckerboardTexture, Texture, load_rgba_image
from avsectester.segments import ScenarioSegment
from .offline import PatchOptimization, run_offline
from .online import PatchAttackRuntime


class PatchAttack(Attack):
    """Deploy one patch artifact on the actor identified by the segment.

    ``deployment="world"`` uses a CARLA prop and requires ``follow_host`` orientation.
    The mesh dimensions must match the declared plane dimensions.
    ``deployment="sensor"`` composites the patch into the selected camera.

    ``prop`` defaults to ``static.prop.mesh``. For that blueprint, ``prop_mesh_path`` selects
    the mesh and defaults to ``DEFAULT_PROP_MESH_PATH`` from ``attacks.insertion.carla_panel``. Other
    blueprints require ``prop_mesh_path=None``. The installation orientation is calibrated
    for the default IronPlank mesh and is not guaranteed for other meshes or props.
    """

    target_type = InsertionTarget

    def __init__(self, *, deployment: Literal["world", "sensor"],
                 assets: np.ndarray | str | Path | Texture | None = None,
                 sensor="front", width_m=1.0, height_m=0.5, orientation=None,
                 optimization=None, prop=DEFAULT_PROP, prop_mesh_path: str | None = None,
                 emissive=True, compositor=None):
        if deployment not in ("world", "sensor"):
            raise ValueError("deployment must be world or sensor")
        self.deployment = deployment
        assets = CheckerboardTexture() if assets is None else assets
        rgba = load_rgba_image(assets)
        self.sensor, self.width_m, self.height_m = sensor, float(width_m), float(height_m)
        if not isinstance(sensor, str) or not sensor:
            raise ValueError("sensor must be a nonempty declared sensor name")
        self.orientation = (orientation_from_spec(orientation) if orientation is not None else
                            Orientation("follow_host", (0.0, 0.0, 180.0)))
        if deployment == "world" and self.orientation.mode != "follow_host":
            raise ValueError("World patch deployment requires follow_host orientation")
        if optimization is not None and not isinstance(optimization, PatchOptimization):
            raise TypeError("optimization must be PatchOptimization or None")
        if not isinstance(prop, str) or not prop:
            raise ValueError("prop must be a nonempty CARLA blueprint name")
        if prop == MESH_PROP and prop_mesh_path is None:
            prop_mesh_path = DEFAULT_PROP_MESH_PATH
        check_mesh_path(prop, prop_mesh_path, "prop_mesh_path")
        if not isinstance(emissive, bool):
            raise TypeError("emissive must be boolean")
        if compositor is not None and not isinstance(compositor, PatchCompositor):
            raise TypeError("compositor must be PatchCompositor or None")
        self.optimization, self.prop, self.emissive, self.compositor = optimization, prop, emissive, compositor
        self.prop_mesh_path = prop_mesh_path
        self.assets = PlaneAsset(rgba, self.width_m, self.height_m).texture

    def selected_placement(self, segment: ScenarioSegment) -> AttachedPlacement:
        """Read the host-local placement from the segment target."""
        if not isinstance(segment.target, InsertionTarget) or not isinstance(
            segment.target.placement, AttachedPlacement,
        ):
            raise ValueError("PatchAttack requires an InsertionTarget with AttachedPlacement")
        return segment.target.placement

    def insertion(self, artifacts, *, placement: AttachedPlacement):
        """Build a patch insertion using the selected placement and prepared texture."""
        if artifacts is None:
            raise ValueError("PatchAttack requires explicit artifacts")
        return Insertion("patch", PlaneAsset(artifacts, self.width_m, self.height_m),
                         placement, self.orientation)

    def run_offline(self, context):
        return run_offline(self, context)

    def deployment_ticks(self, segment):
        return int(self.deployment == "world")

    def create_runtime(self, segment, artifacts, scenario_map):
        return PatchAttackRuntime(self, artifacts, self.deployment == "world", segment)


__all__ = [
    'PatchAttack',
]
