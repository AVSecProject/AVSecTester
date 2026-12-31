"""Access to the motion predictor inside a driving system, for attacks on other road users.

A driving adapter that exposes its predictor binds one scorer and describes it with
``MotionPrediction``. Attacks reach every predictor through this record. A white-box attack asks
the scorer for gradients. A query-access attack reads only its outputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from avsectester.validation import require_positive_integer, require_positive_number


@dataclass(frozen=True)
class ObservedActor:
    """Recent motion of one road user in world coordinates, oldest sample first.

    ``states`` has shape ``(T, 5)``: x, y, yaw, x velocity and y velocity in meters, radians and
    m/s. Samples are one predictor time step apart. ``category`` is an ``ActorState`` category.
    """

    states: np.ndarray = field(repr=False)
    category: str = "vehicle"


@dataclass(frozen=True)
class PredictionTarget:
    """What the predictor sees at one time besides the attacked road user.

    ``ego`` holds x, y and yaw of the ego vehicle. ``category`` belongs to the attacked road user.
    """

    ego: np.ndarray
    others: tuple[ObservedActor, ...] = ()
    category: str = "vehicle"


@dataclass(frozen=True)
class PredictedPaths:
    """Predicted future of the attacked road user for each input.

    ``positions`` is ``(B, modes, steps, 2)`` in world coordinates. Its first step lies one
    ``time_step`` after the last observed sample. ``confidences`` is ``(B, modes)``.
    """

    positions: Any
    confidences: Any
    time_step: float

    @property
    def requires_grad(self) -> bool:
        """Whether gradients flow from the positions to the observed states."""
        return bool(getattr(self.positions, "requires_grad", False))


@dataclass(frozen=True)
class MotionPrediction:
    """The scorer that runs a driving system's motion predictor.

    The scorer maps a ``(B, history_steps, 5)`` tensor of attacked states, laid out as in
    ``ObservedActor``, and one ``PredictionTarget`` per input to ``PredictedPaths``. Samples are
    ``time_step`` seconds apart.
    """

    paths_id: str
    history_steps: int
    time_step: float

    def __post_init__(self) -> None:
        require_positive_integer(self.history_steps, "history_steps")
        require_positive_number(self.time_step, "time_step")


__all__ = ['ObservedActor', 'PredictionTarget', 'PredictedPaths', 'MotionPrediction']
