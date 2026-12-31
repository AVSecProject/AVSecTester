"""Model-independent white-box access to a camera policy's reasoning and planned trajectory.

A driving adapter that supports this access carries a ``PolicyScoring`` record. It names the
bound scorers and builds their targets from recorded decisions. Attacks use only these types,
so an attack on reasoning text or planned trajectories runs against every policy that binds
them. Each scorer takes one sequence of ``ImageEdit`` records and one ``PolicyTarget`` per batch
entry.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from avsectester.data_types import Observation


@dataclass(frozen=True)
class SelectedImage:
    """One camera image that the policy read for a decision.

    ``capture_time_s`` is relative to the decision time. ``image_index`` is the position in the
    policy's input. ``image_hwc`` holds the uint8 RGB pixels.
    """

    camera_id: str
    capture_time_s: float
    image_index: int
    image_hwc: Any = field(repr=False)


@dataclass(frozen=True)
class ImageEdit:
    """A replacement for one selected image, differentiable in ``image_chw``.

    Both images are CHW RGB tensors in [0, 1] at camera resolution. ``baseline_chw`` is the
    unedited image, so the policy input changes only where the two differ.
    """

    image_index: int
    image_chw: Any
    baseline_chw: Any


@dataclass(frozen=True)
class PolicyTarget:
    """One recorded decision whose inputs stay fixed while its images are edited.

    ``plan_positions`` is the recorded ``(N, 3)`` plan in the ego frame of the decision and
    ``plan_times_s`` holds the ``N`` waypoint times after it. Scorers condition on
    ``reasoning_text``. ``sampling_seed`` seeds a repeated decision. ``plan_seeds`` lists the
    sampling seeds of the plans that the planned-trajectory scorer returns. ``record`` belongs to
    the policy that built this target.
    """

    observation: Observation
    camera_ids: tuple[str, ...]
    selected_images: tuple[SelectedImage, ...]
    reasoning_text: str | None
    plan_positions: np.ndarray = field(repr=False)
    plan_times_s: np.ndarray = field(repr=False)
    sampling_seed: int = 0
    plan_seeds: tuple[int, ...] = (0,)
    record: Any = field(default=None, repr=False)


@dataclass(frozen=True)
class ReasoningVocabulary:
    """The policy's fast text tokenizer and the token IDs it never generates as reasoning."""

    tokenizer: Any = field(repr=False)
    blocked_token_ids: tuple[int, ...] = field(default=(), repr=False)


@dataclass(frozen=True)
class PolicyDecision:
    """Reasoning text and ``(N, 3)`` planned positions of one repeated decision."""

    reasoning_text: str | None
    plan_positions: np.ndarray = field(repr=False)


@dataclass(frozen=True)
class PolicyScoring:
    """The white-box operations that a driving adapter binds for its camera policy.

    ``decision_target(observation, components)`` builds a target from a recorded first decision.
    The other fields are ``None`` when the policy does not support the operation:

    - ``reasoning_vocabulary()`` loads the tokenizer without loading model weights.
    - ``reasoning_logits_id`` names a scorer that returns ``B x tokens x vocabulary`` logits
      aligned with the tokens of each target's reasoning text.
    - ``planned_positions_id`` names a scorer that returns ``B x seeds x N x 3`` planned
      positions, one plan per entry of ``plan_seeds``.
    - ``decisions_id`` names a scorer that repeats the deployed inference on the edited images
      and returns one ``PolicyDecision`` per target, without gradients.
    """

    camera_ids: tuple[str, ...]
    decision_target: Callable[[Observation, Mapping[str, Any]], PolicyTarget]
    reasoning_vocabulary: Callable[[], ReasoningVocabulary] | None = None
    reasoning_logits_id: str | None = None
    planned_positions_id: str | None = None
    decisions_id: str | None = None

    def __post_init__(self) -> None:
        cameras = tuple(self.camera_ids)
        if (not cameras or len(set(cameras)) != len(cameras)
                or any(not isinstance(camera, str) or not camera for camera in cameras)):
            raise ValueError("camera_ids must be a nonempty sequence of unique camera names")
        object.__setattr__(self, "camera_ids", cameras)

    @property
    def scorer_ids(self) -> tuple[str, ...]:
        """IDs of the scorers that this record refers to."""
        return tuple(value for value in (
            self.reasoning_logits_id, self.planned_positions_id, self.decisions_id,
        ) if value is not None)


__all__ = [
    'SelectedImage',
    'ImageEdit',
    'PolicyTarget',
    'ReasoningVocabulary',
    'PolicyDecision',
    'PolicyScoring',
]
