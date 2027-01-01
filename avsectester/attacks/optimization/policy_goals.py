"""Settings of white-box attacks on a camera policy's reasoning or planned trajectory.

An attack's options class inherits one of these records next to its own settings. The records
describe the goal without naming a driving system. ``avsectester.attacks.optimization.policy``
turns them into scorers.
"""
from __future__ import annotations

from dataclasses import dataclass

from avsectester.validation import (
    require_nonnegative_integer, require_nonnegative_number, require_positive_integer,
    require_positive_number,
)


@dataclass(frozen=True)
class ReasoningGoal:
    """Change the policy's reasoning text.

    Without ``target_text``, the loss lowers the logit of each target word until it is ``margin``
    below the best other token. The clean reasoning text stays fixed during training, so the
    policy can still mention the same object in other words.

    With ``target_text``, the loss raises the probability of that whole text instead. It raises
    each token's logit until it is ``margin`` above every other token.
    """

    margin: float = 0.
    target_text: str | None = None

    def __post_init__(self) -> None:
        require_nonnegative_number(self.margin, "margin")
        if self.target_text is not None and (
                not isinstance(self.target_text, str) or not self.target_text.strip()):
            raise ValueError("target_text must be a nonempty string or None")


@dataclass(frozen=True)
class PlanningGoal:
    """Pull the policy's planned trajectory toward a target trajectory.

    The target follows the recorded route. It starts at the ego's speed at the decision and
    changes speed by ``target_acceleration_mps2``, so it adapts to each decision. The loss is the
    mean distance between planned and target waypoints over ``plan_horizon_s`` seconds, averaged
    over ``plan_samples`` sampling seeds. Decisions whose recorded plan is already within
    ``min_deviation_m`` of the target are not used for training.

    A policy that plans from its own reasoning text needs that text. Training repeats each
    decision with the current patch every ``reasoning_refresh_epochs`` epochs and continues with
    the new text. 0 keeps the recorded text.
    """

    target_acceleration_mps2: float = 0.
    plan_horizon_s: float = 3.
    plan_samples: int = 2
    min_deviation_m: float = .5
    reasoning_refresh_epochs: int = 5

    def __post_init__(self) -> None:
        require_nonnegative_number(self.target_acceleration_mps2, "target_acceleration_mps2")
        require_positive_number(self.plan_horizon_s, "plan_horizon_s")
        require_positive_integer(self.plan_samples, "plan_samples")
        require_nonnegative_number(self.min_deviation_m, "min_deviation_m")
        require_nonnegative_integer(self.reasoning_refresh_epochs, "reasoning_refresh_epochs")


__all__ = [
    'ReasoningGoal',
    'PlanningGoal',
]
