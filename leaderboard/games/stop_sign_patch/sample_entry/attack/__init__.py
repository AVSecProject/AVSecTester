"""Sample entry for the stop sign patch game."""

import numpy as np

from avsectester.attack import OfflineContext
from avsectester.implemented_attacks.stop_sign_patch_attack.attack import StopSignPatchAttack
from avsectester.rendering import STOP_SIGN_FACE, Harmonizer, load_rgba_image


class RandomNoisePatch(StopSignPatchAttack):
    """Fill the patch region with random colors. Replace ``run_offline`` with your training."""

    def __init__(self, seed: int = 0, harmonizer: Harmonizer | None = None) -> None:
        super().__init__(harmonizer=harmonizer)
        self.seed = seed

    def run_offline(self, context: OfflineContext) -> np.ndarray:
        """Return the replica texture. ``context.segments`` holds the training segments."""
        texture = load_rgba_image(STOP_SIGN_FACE)
        colors = np.random.default_rng(self.seed).integers(0, 256, (*self.mask.shape, 3), dtype=np.uint8)
        texture[self.mask, :3] = colors[self.mask]
        return texture
