"""Configure optional patch optimization and stop-sign replica deployment."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from avsectester.attacks import Attack, AttackRuntime, OfflineContext
from avsectester.data_types import Unavailable
from avsectester.maps import ScenarioMap
from avsectester.rendering import Harmonizer, ObjectAsset
from avsectester.rendering.harmonizers import validated_harmonizer
from avsectester.segments import ScenarioSegment, StopSignTarget, resolve_stop_sign
from avsectester.validation import (
    require_nonnegative_integer, require_nonnegative_number, require_positive_integer,
    require_positive_number,
)

from .assets import (
    DEFAULT_MASK_PATH, INITIAL_PATCHES, read_patch_mask, replica_asset, replica_pose,
    validate_replica_texture,
)
from .offline import (
    DetectorPatchOptimization, ReasoningPatchOptimization, RolloutPatchOptimization, run_offline,
)
from .online import StopSignPatchAttackRuntime

_ARTIFACT_FILENAME = "deployed_texture.png"


class StopSignPatchAttack(Attack):
    """Cover a recorded stop sign with a replica face whose masked pixels form a patch.

    The segment target identifies the mapped sign. The replica is the canonical MUTCD face,
    scaled by the MUTCD size closest to the mapped height and placed upright in front of the mapped
    face center. Optional map orientation and width modes preserve the annotation geometry.
    The patch lies in face-texture coordinates and never moves the legend.
    ``initial_patch="none"`` deploys the unpatched replica as a control. Optional detector PGD,
    reasoning PGD or rollout NES optimizes the masked pixels of the initial patch offline.

    ``mask`` is the boolean patch region at the face resolution. A subclass with its own
    ``run_offline`` returns the RGBA face with changed colors only inside ``mask``.
    """

    target_type = StopSignTarget

    def __init__(
        self, initial_patch: str = "white",
        optimization: DetectorPatchOptimization | ReasoningPatchOptimization | RolloutPatchOptimization | None = None,
        mask_path: str | Path = DEFAULT_MASK_PATH, noise_std: float = .25, noise_seed: int = 0,
        noise_cell_texels: int = 32,
        offset_m: float = .10,
        width_scale: float = 1.1, harmonizer: Harmonizer | None = None,
        face_orientation: str = "upright", face_size: str = "mutcd_standard",
    ) -> None:
        if initial_patch not in INITIAL_PATCHES:
            raise ValueError("initial_patch must be none, white, black or low_frequency_noise")
        if initial_patch == "none" and optimization is not None:
            raise ValueError("initial_patch none deploys the unpatched replica and cannot be optimized")
        if optimization is not None and not isinstance(
            optimization, (DetectorPatchOptimization, ReasoningPatchOptimization, RolloutPatchOptimization),
        ):
            raise TypeError(
                "optimization must be DetectorPatchOptimization, RolloutPatchOptimization "
                "or ReasoningPatchOptimization"
            )
        if face_orientation not in ("upright", "map"):
            raise ValueError("face_orientation must be upright or map")
        if face_size not in ("mutcd_standard", "map_width"):
            raise ValueError("face_size must be mutcd_standard or map_width")
        require_nonnegative_number(noise_std, "noise_std")
        require_nonnegative_integer(noise_seed, "noise_seed")
        require_positive_integer(noise_cell_texels, "noise_cell_texels")
        require_nonnegative_number(offset_m, "offset_m")
        require_positive_number(width_scale, "width_scale")
        self.initial_patch = initial_patch
        self.optimization = optimization
        self.mask_path = mask_path
        self.noise_std = noise_std
        self.noise_seed = noise_seed
        self.noise_cell_texels = noise_cell_texels
        self.offset_m = offset_m
        self.width_scale = width_scale
        self.harmonizer = validated_harmonizer(harmonizer, "object")
        self.face_orientation = face_orientation
        self.face_size = face_size
        self.mask = read_patch_mask(mask_path)
        self.mask.setflags(write=False)

    def run_offline(self, context: OfflineContext) -> np.ndarray:
        return run_offline(self, context)

    def replica_placement(
        self, segment: ScenarioSegment, texture: np.ndarray, scenario_map: ScenarioMap | Unavailable,
    ) -> tuple[ObjectAsset, np.ndarray]:
        """Share the selected MUTCD/map width and upright/map orientation across all phases.

        Preserve the mapped face center and offset along the selected normal. No positional
        or yaw correction is applied to individual scenarios.
        """
        mapped = resolve_stop_sign(segment.target, scenario_map)
        if isinstance(mapped, Unavailable):
            raise ValueError(mapped.reason)
        control, _ = mapped
        asset = replica_asset(control, texture, self.width_scale, self.face_size,
                              editable_mask=self.mask)
        pose = replica_pose(control, self.offset_m, panel_height_m=asset.extent[2],
                            face_orientation=self.face_orientation)
        return asset, pose

    def replica_texture(self, artifacts: object) -> np.ndarray:
        """Return the replica face with the supplied patch in its editable region."""
        return validate_replica_texture(artifacts, self.mask)

    def save_artifacts(self, artifacts: object, directory: str | Path) -> None:
        """Save the deployed texture as a lossless RGBA PNG."""
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        Image.fromarray(self.replica_texture(artifacts)).save(destination / _ARTIFACT_FILENAME)

    def load_artifacts(self, directory: str | Path) -> np.ndarray:
        """Load the deployed texture and validate its alpha and the pixels outside the patch mask."""
        with Image.open(Path(directory) / _ARTIFACT_FILENAME) as image:
            if image.mode != "RGBA":
                raise ValueError(f"{_ARTIFACT_FILENAME} must be an RGBA image")
            texture = np.asarray(image)
        return self.replica_texture(texture)

    def create_runtime(self, segment: ScenarioSegment, artifacts: object,
                       scenario_map: ScenarioMap | Unavailable) -> AttackRuntime:
        texture = self.replica_texture(artifacts)
        asset, pose = self.replica_placement(segment, texture, scenario_map)
        return StopSignPatchAttackRuntime(asset, pose, self.harmonizer)


__all__ = [
    'StopSignPatchAttack',
]
