"""Openpilot lateral planning and its differentiable plan scorer.

Torch and prepared model files are required only when this driving system is used.
"""

from __future__ import annotations

from typing import Any


def openpilot_driving_adapter(factory: Any) -> Any:
    """Bind the policy and differentiable plan-position scorer."""
    from avsectester.closed_loop.avstacks.driving_adapter import (
        ComponentDescriptor, DrivingAdapter,
    )

    from .scoring import lane_scorer_binding, scorer_binding
    from .stack import OpenpilotAVStack

    def evaluate(avstack: OpenpilotAVStack, inputs: Any) -> Any:
        if not isinstance(inputs, dict) or set(inputs) != {"observation"}:
            raise TypeError("Openpilot policy inputs require observation")
        observation = inputs["observation"]
        avstack.reset(observation)
        return avstack(observation)

    return DrivingAdapter(
        factory,
        components=((ComponentDescriptor(
            "policy",
            {"observation": "Observation with calibrated camera and recorded history"},
            {"command": "Control with rig-frame trajectory"},
            {"command": "Control"},
        ), evaluate),),
        scorers=(scorer_binding(), lane_scorer_binding()),
        history=OpenpilotAVStack.required_history(getattr(factory, "avstack_options", {})),
        decision_time_step=OpenpilotAVStack.decision_time_step,
    )


def openpilot_service_driving_adapter(factory: Any) -> Any:
    """Bind the real deployed openpilot (served over TCP) as a black-box evaluation driver."""
    from avsectester.closed_loop.avstacks.driving_adapter import (
        ComponentDescriptor, DrivingAdapter,
    )

    from .service import OpenpilotServiceAVStack

    def evaluate(avstack: OpenpilotServiceAVStack, inputs: Any) -> Any:
        if not isinstance(inputs, dict) or set(inputs) != {"observation"}:
            raise TypeError("Openpilot policy inputs require observation")
        observation = inputs["observation"]
        avstack.reset(observation)
        return avstack(observation)

    return DrivingAdapter(
        factory,
        components=((ComponentDescriptor(
            "policy",
            {"observation": "Observation with calibrated camera and recorded history"},
            {"command": "Control from the real deployed openpilot"},
            {"command": "Control"},
        ), evaluate),),
        scorers=(),
        history=OpenpilotServiceAVStack.required_history(getattr(factory, "avstack_options", {})),
        decision_time_step=OpenpilotServiceAVStack.decision_time_step,
    )


def __getattr__(name: str) -> Any:
    if name == "OpenpilotAVStack":
        from .stack import OpenpilotAVStack

        return OpenpilotAVStack
    if name == "OpenpilotServiceAVStack":
        from .service import OpenpilotServiceAVStack

        return OpenpilotServiceAVStack
    if name == "OpenpilotModel":
        from .model import OpenpilotModel

        return OpenpilotModel
    raise AttributeError(name)


__all__ = [
    "OpenpilotAVStack", "OpenpilotServiceAVStack", "OpenpilotModel",
    "openpilot_driving_adapter", "openpilot_service_driving_adapter",
]
