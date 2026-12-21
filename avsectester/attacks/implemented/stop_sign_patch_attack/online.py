"""Deploy one replica stop-sign face during online setup."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from avsectester.attacks import AttackRuntime, OnlineContext
from avsectester.attacks.insertion import InsertObject
from avsectester.rendering import Harmonizer, ObjectAsset


REPLICA_OBJECT_ID = "stop_sign_replica"
REPLICA_TEXTURE_OUTPUT = "stop_sign_replica_texture"


class StopSignPatchAttackRuntime(AttackRuntime):
    """Insert one replica face. The simulator owns subsequent capture and cleanup."""

    def __init__(self, asset: ObjectAsset, world_from_object: np.ndarray,
                 harmonizer: Harmonizer | None = None) -> None:
        self.asset = asset
        self.harmonizer = harmonizer
        self.world_from_object = world_from_object.copy()

    def setup(self, context: OnlineContext) -> Sequence[InsertObject]:
        context.record_output(REPLICA_TEXTURE_OUTPUT, self.asset.surfaces[0].texture)
        return (InsertObject(REPLICA_OBJECT_ID, self.asset, self.world_from_object,
                             harmonizer=self.harmonizer),)
