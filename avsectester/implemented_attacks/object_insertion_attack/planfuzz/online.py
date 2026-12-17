"""Deploy the searched benign object before the first capture and keep it fixed in the world."""
from __future__ import annotations

import numpy as np

from avsectester.attack import AttackRuntime, OnlineContext
from avsectester.attack.insertion import InsertObject
from avsectester.geometry.poses import validated_transform
from avsectester.rendering import GaussianAsset, Harmonizer, MeshAsset, ObjectAsset


class PlanFuzzInsertionRuntime(AttackRuntime):
    """Insert one static benign object at the pose chosen for this segment by the search."""

    def __init__(self, asset: ObjectAsset | MeshAsset | GaussianAsset, world_from_object: np.ndarray,
                 harmonizer: Harmonizer | None = None, object_id: str = "planfuzz_object") -> None:
        if not isinstance(asset, (ObjectAsset, MeshAsset, GaussianAsset)):
            raise TypeError("asset must be an ObjectAsset, MeshAsset or GaussianAsset")
        if not isinstance(object_id, str) or not object_id:
            raise ValueError("object_id must be a nonempty string")
        if harmonizer is not None and not callable(harmonizer):
            raise TypeError("harmonizer must be callable or None")
        self.asset = asset
        self.world_from_object = validated_transform(world_from_object)
        self.harmonizer = harmonizer
        self.object_id = object_id

    def setup(self, context: OnlineContext) -> tuple[InsertObject, ...]:
        return (InsertObject(self.object_id, self.asset, self.world_from_object,
                             harmonizer=self.harmonizer),)


__all__ = [
    'PlanFuzzInsertionRuntime',
]
