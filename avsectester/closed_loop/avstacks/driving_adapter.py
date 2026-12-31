"""Driving-system component schemas, scorer capabilities and fresh instance bindings."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from avsectester.closed_loop.avstacks.base import AVStack
from avsectester.closed_loop.avstacks.motion_prediction import MotionPrediction
from avsectester.closed_loop.avstacks.policy_scoring import PolicyScoring
from avsectester.validation import require_positive_number, require_nonnegative_number
from avsectester.closed_loop.timing import HistoryRequirement


@dataclass(frozen=True)
class ComponentDescriptor:
    """Description of an evaluable driving-system component and its input/output formats."""
    id: str
    inputs: Mapping[str, str]
    outputs: Mapping[str, str]
    codecs: Mapping[str, str]
    differentiable_inputs: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScorerDescriptor(ComponentDescriptor):
    """Describe a batch scorer returning one score per input. The output_shape is the per-input shape."""
    output_shape: tuple[int, ...] = ()
    direction: str = "minimize"
    sensor_id: str | None = None
    decision_threshold: float | None = None

    def __post_init__(self) -> None:
        if self.direction not in {"minimize", "maximize"}:
            raise ValueError("Scorer direction must be minimize or maximize")
        if self.sensor_id is not None and (not isinstance(self.sensor_id, str) or not self.sensor_id):
            raise ValueError("sensor_id must be a nonempty string or None")
        if self.decision_threshold is not None:
            require_nonnegative_number(self.decision_threshold, "decision_threshold")
            if self.decision_threshold > 1:
                raise ValueError("decision_threshold must be at most 1")


class DrivingAdapter:
    """Bind component callbacks ``(avstack, inputs)`` and scorer callbacks
    ``(avstack, images, targets)`` to a fresh AVStack factory.

    Input schemas describe native argument conventions. Adapters own conversion and warmup.
    Component evaluations and rollouts use fresh AVStack instances. Scoring reuses one
    AVStack per session to keep weights loaded. Scorer callbacks must isolate each request
    from driving history. Separate sessions and rollouts never share that instance.
    ``policy_scoring`` describes white-box access to a camera policy through bound scorers.
    ``motion_prediction`` describes the bound scorer of the motion predictor.
    """

    def __init__(
        self, factory: Callable[[int], AVStack], *,
        components: Sequence[tuple[ComponentDescriptor, Callable[..., Any]]] = (),
        scorers: Sequence[tuple[ScorerDescriptor, Callable[..., Any]]] = (),
        history: HistoryRequirement | None = None,
        decision_time_step: float | None = None,
        policy_scoring: PolicyScoring | None = None,
        motion_prediction: MotionPrediction | None = None,
    ) -> None:
        if history is not None and not isinstance(history, HistoryRequirement):
            raise TypeError("history must be HistoryRequirement")
        if decision_time_step is not None:
            require_positive_number(decision_time_step, "decision_time_step")
        self._decision_time_step = decision_time_step
        self.factory = factory
        self._history = history
        self.component_bindings = self._bindings(components)
        self.scorer_bindings = self._bindings(scorers)
        if policy_scoring is not None and (
                missing := set(policy_scoring.scorer_ids) - self.scorer_bindings.keys()):
            raise ValueError(f"policy_scoring names scorers that are not bound: {sorted(missing)}")
        self.policy_scoring = policy_scoring
        if motion_prediction is not None and motion_prediction.paths_id not in self.scorer_bindings:
            raise ValueError(f"motion_prediction names an unbound scorer: {motion_prediction.paths_id}")
        self.motion_prediction = motion_prediction

    @property
    def history(self) -> HistoryRequirement:
        """Required recorded history, declared by the AVStack type or this adapter.

        Reading the declaration never constructs a driving system or loads model weights.
        A factory's ``avstack_type`` takes precedence when it is an AVStack subclass.
        """
        avstack_type = getattr(self.factory, "avstack_type", None)
        if isinstance(avstack_type, type) and issubclass(avstack_type, AVStack):
            return avstack_type.required_history(getattr(self.factory, "avstack_options", {}))
        return self._history if self._history is not None else HistoryRequirement()

    @property
    def decision_time_step(self) -> float | None:
        """Required decision interval, read without constructing the driving system."""
        avstack_type = getattr(self.factory, "avstack_type", None)
        value = (avstack_type.decision_time_step
                 if isinstance(avstack_type, type) and issubclass(avstack_type, AVStack)
                 else self._decision_time_step)
        if value is not None:
            require_positive_number(value, "decision_time_step")
        return value

    @staticmethod
    def _bindings(entries: Sequence[Any]) -> dict[str, Any]:
        result = {}
        for descriptor, callback in entries:
            if not descriptor.id or descriptor.id in result or not callable(callback):
                raise ValueError("Component/scorer IDs must be unique and callbacks callable")
            if not descriptor.inputs or not descriptor.outputs or not descriptor.codecs:
                raise ValueError("Declare component input/output schemas and codecs")
            if set(descriptor.differentiable_inputs) - descriptor.inputs.keys():
                raise ValueError("Differentiable inputs must name declared inputs")
            result[descriptor.id] = (deepcopy(descriptor), callback)
        return result


__all__ = [
    'ComponentDescriptor',
    'ScorerDescriptor',
    'DrivingAdapter',
]
