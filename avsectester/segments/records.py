"""Data contracts for selected windows and selection records."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, get_args

from avsectester.datasets.base import FrameReference

from .targets import SegmentTarget


Part = Literal["train", "validation", "test"]
"""One scenario partition in a selected segment set."""
_PARTS = get_args(Part)


@dataclass(frozen=True)
class ScenarioSegment:
    """One scenario interval with inclusive start, exclusive stop and optional target.

    The stop reference identifies the terminal state. The partition applies to the entire
    scenario. A target of None denotes a time window alone.
    """

    scenario_id: str
    start: FrameReference
    stop: FrameReference
    target: SegmentTarget | None = None
    part: Part | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.scenario_id, str) or not self.scenario_id.strip():
            raise ValueError("scenario_id must be nonempty text")
        if not isinstance(self.start, FrameReference) or not isinstance(self.stop, FrameReference):
            raise TypeError("segment boundaries must be frame references")
        if self.start.scenario_id != self.scenario_id or self.stop.scenario_id != self.scenario_id:
            raise ValueError("segment boundaries must belong to its scenario")
        if self.stop.position <= self.start.position:
            raise ValueError("segment stop must follow start and include the terminal state")
        if self.target is not None:
            if not isinstance(self.target, SegmentTarget):
                raise TypeError("target must be a SegmentTarget or None")
            self.target.validate_window(self.start, self.stop)
        if self.part is not None and self.part not in _PARTS:
            raise ValueError(f"Unknown part {self.part!r}. Choose from {_PARTS}")

    @property
    def decision_steps(self) -> int:
        """Number of decisions between the inclusive start and exclusive stop."""
        return self.stop.position - self.start.position


@dataclass(frozen=True)
class SelectionRecord:
    """Record a scenario's selection status and the selector's explanations."""

    scenario_id: str
    status: Literal["selected", "no_segments", "skipped"]
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.scenario_id, str) or not self.scenario_id.strip():
            raise ValueError("scenario_id must be nonempty text")
        if self.status not in ("selected", "no_segments", "skipped"):
            raise ValueError(f"Unknown selection status {self.status!r}")
        if not isinstance(self.reasons, (tuple, list)) or any(
            not isinstance(reason, str) or not reason.strip() for reason in self.reasons
        ):
            raise ValueError("reasons must be a sequence of nonempty strings")
        object.__setattr__(self, "reasons", tuple(self.reasons))


def validate_segments(segments: Sequence[ScenarioSegment]) -> tuple[ScenarioSegment, ...]:
    """Check segment types, repeated segments and partition rules for every source."""
    ordered = tuple(segments)
    parts: dict[str, Part | None] = {}
    seen: dict[str, list[ScenarioSegment]] = {}
    for index, segment in enumerate(ordered):
        if not isinstance(segment, ScenarioSegment):
            raise TypeError(f"Segment {index} must be a ScenarioSegment")
        if parts.setdefault(segment.scenario_id, segment.part) != segment.part:
            raise ValueError(f"Segment {index} ({segment.scenario_id}) conflicts with its scenario's part")
        previous = seen.setdefault(segment.scenario_id, [])
        if segment in previous:
            raise ValueError(f"Segment {index} ({segment.scenario_id}) repeats an earlier segment")
        previous.append(segment)
    if None in parts.values() and any(part is not None for part in parts.values()):
        raise ValueError("Segments must be either all partitioned or all unpartitioned")
    return ordered


__all__ = [
    "Part", "ScenarioSegment", "SelectionRecord", "validate_segments",
]
