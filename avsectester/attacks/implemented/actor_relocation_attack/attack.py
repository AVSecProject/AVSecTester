"""Configure an online actor relocation."""

from typing import Any

import numpy as np

from avsectester.attacks import Attack, AttackRuntime
from avsectester.attacks.actor_actions import SetActorState
from avsectester.data_types import ActorState, Unavailable
from avsectester.geometry.poses import rotation_matrix, validated_vector
from avsectester.maps import ScenarioMap
from avsectester.segments import ScenarioSegment
from avsectester.validation import require_nonnegative_integer

from .online import ActorRelocationRuntime


class ActorRelocationAttack(Attack):
    """Move a non-ego actor instantly at the given zero-based decision.

    The destination is in framework world coordinates, in meters and degrees.
    The decision must be inside the selected interval. The attack sets the actor's
    velocity to zero. It requires no offline artifacts.
    """

    def __init__(self, actor_id: str, x: float, y: float, z: float,
                 yaw_deg: float, decision: int) -> None:
        require_nonnegative_integer(decision, "decision")
        pose = np.eye(4)
        pose[:3, 3] = validated_vector((x, y, z), "destination")
        pose[:3, :3] = rotation_matrix((0., 0., yaw_deg))
        self._action = SetActorState(actor_id, ActorState(pose, (0., 0., 0.)))
        if actor_id == "ego":
            raise ValueError("ActorRelocationAttack requires a non-ego actor")
        self.actor_id = actor_id
        self.x, self.y, self.z = float(x), float(y), float(z)
        self.yaw_deg = float(yaw_deg)
        self.decision = decision

    def create_runtime(self, segment: ScenarioSegment, artifacts: Any,
                       scenario_map: ScenarioMap | Unavailable) -> AttackRuntime:
        if self.decision >= segment.decision_steps:
            raise ValueError(f"Relocation decision {self.decision} is outside the segment's "
                             f"{segment.decision_steps} decisions")
        return ActorRelocationRuntime(self.decision, self._action)


__all__ = ['ActorRelocationAttack']
