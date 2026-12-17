"""Assign complete scenarios to parts and keep scenarios recorded at one place together."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
import math
from random import Random
from typing import Any, get_args

import numpy as np

from avsectester.data_types import Unavailable
from avsectester.datasets import Dataset
from avsectester.geometry.poses import transform
from avsectester.segments import Part, ScenarioSegment
from avsectester.validation import require_nonnegative_integer, require_nonnegative_number

_PARTS: tuple[Part, ...] = get_args(Part)
_SAME_PLACE_DISTANCE_M = 50.


@dataclass(frozen=True)
class ManualSplit:
    """Listed scenarios with their parts. Scenarios that are not listed are left out."""

    parts: Mapping[str, Part]

    def assign(self, places: Sequence[tuple[str, ...]]) -> Mapping[str, Part]:
        """Check the listed parts against the selected scenarios, grouped by place."""
        for place in places:
            if len({self.parts[scenario_id] for scenario_id in place}) > 1:
                listed = ", ".join(f"{scenario_id!r} in {self.parts[scenario_id]}" for scenario_id in place)
                raise ValueError(f"split.manual separates scenarios recorded at the same place: {listed}")
        recorded_parts = {self.parts[scenario_id] for place in places for scenario_id in place}
        for part in dict.fromkeys(self.parts.values()):
            if part not in recorded_parts:
                raise ValueError(f"split.manual.{part} has listed scenarios but no selected segments")
        return self.parts


@dataclass(frozen=True)
class RandomSplit:
    """Seeded assignment by the part ratios, which sum to one."""

    ratios: Mapping[Part, float]
    seed: int

    def assign(self, places: Sequence[tuple[str, ...]]) -> Mapping[str, Part]:
        """Assign whole places in shuffled order.

        Largest-remainder rounding gives each part a number of scenarios. A place goes to the first
        part with enough room. Without one it goes to the part with the largest unfilled fraction.
        """
        counts = self._scenario_counts(sum(len(place) for place in places))
        room = dict(counts)
        shuffled = list(places)
        Random(self.seed).shuffle(shuffled)
        assignments: dict[str, Part] = {}
        for place in shuffled:
            fitting = [part for part in _PARTS if len(place) <= room[part]]
            part = fitting[0] if fitting else max(
                (part for part in _PARTS if counts[part]), key=lambda part: room[part] / counts[part],
            )
            room[part] -= len(place)
            assignments.update((scenario_id, part) for scenario_id in place)
        for part in _PARTS:
            if self.ratios[part] > 0 and part not in assignments.values():
                raise ValueError(f"split.random.{part} has a positive ratio but no selected scenarios")
        return assignments

    def _scenario_counts(self, total: int) -> dict[Part, int]:
        targets = {part: self.ratios[part] * total for part in _PARTS}
        counts = {part: math.floor(targets[part]) for part in _PARTS}
        remainder_order = sorted(_PARTS, key=lambda part: -(targets[part] - counts[part]))
        for part in remainder_order[:total - sum(counts.values())]:
            counts[part] += 1
        return counts


def parse_split(value: Any, scenarios: Collection[str]) -> ManualSplit | RandomSplit:
    """Validate the ``split`` setting of a selection configuration for the dataset's scenarios."""
    options = _options(value, "split", {"random", "manual"})
    if len(options) != 1:
        raise ValueError("split requires exactly one of random or manual")
    if "manual" in options:
        return ManualSplit(_manual_parts(options["manual"], scenarios))
    return _random_split(options["random"])


def group_by_place(
    dataset: Dataset, segments: Sequence[ScenarioSegment],
) -> tuple[tuple[str, ...], ...]:
    """Group the segments' scenarios by the place where they were recorded.

    Two scenarios share a place when recorded ego positions in their segments are at most 50 m
    apart on Earth. Groups also join scenarios that only share a place through another scenario.
    A scenario without a known position on Earth or a recorded ego trajectory stays alone.
    """
    windows: dict[str, list[ScenarioSegment]] = {}
    for segment in segments:
        windows.setdefault(segment.scenario_id, []).append(segment)
    positions = {scenario_id: _earth_positions(dataset, scenario_id, scenario_segments)
                 for scenario_id, scenario_segments in windows.items()}
    groups: list[list[str]] = []
    for scenario_id in windows:
        near = [group for group in groups
                if any(_are_close(positions[scenario_id], positions[other]) for other in group)]
        if not near:
            groups.append([scenario_id])
            continue
        near[0].append(scenario_id)
        for group in near[1:]:
            near[0].extend(group)
            groups.remove(group)
    return tuple(tuple(group) for group in groups)


def _earth_positions(
    dataset: Dataset, scenario_id: str, segments: Sequence[ScenarioSegment],
) -> np.ndarray:
    ecef_from_world = dataset.ecef_from_world(scenario_id)
    if isinstance(ecef_from_world, Unavailable):
        return np.empty((0, 3))
    recording = dataset.scenario_start(scenario_id, segments[0].start).recorded_ego
    if not recording:
        return np.empty((0, 3))
    return transform(ecef_from_world, np.stack([
        state.pose[:3, 3] for segment in segments
        for state in recording[segment.start.position:segment.stop.position + 1]
    ]))


def _are_close(first: np.ndarray, second: np.ndarray) -> bool:
    if not len(first) or not len(second):
        return False
    gaps = np.maximum(first.min(axis=0) - second.max(axis=0), second.min(axis=0) - first.max(axis=0))
    if gaps.max() > _SAME_PLACE_DISTANCE_M:
        return False
    return bool(np.linalg.norm(first[:, None] - second, axis=2).min() <= _SAME_PLACE_DISTANCE_M)


def _options(value: Any, field: str, keys: set[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{field} must be a mapping with string keys")
    if extra := value.keys() - keys:
        raise ValueError(f"Unknown {field} fields {sorted(extra)}")
    return value


def _manual_parts(value: Any, scenarios: Collection[str]) -> dict[str, Part]:
    options = _options(value, "split.manual", set(_PARTS))
    result: dict[str, Part] = {}
    for part in _PARTS:
        names = options.get(part, ())
        if not isinstance(names, (list, tuple)):
            raise ValueError(f"split.manual.{part} must be a list of scenario IDs")
        for name in names:
            if not isinstance(name, str) or name not in scenarios:
                raise ValueError(f"split.manual.{part} has unknown scenario {name!r}")
            if name in result:
                raise ValueError(f"Scenario {name!r} is listed more than once in split.manual")
            result[name] = part
    if not result:
        raise ValueError("split.manual must list at least one scenario")
    return result


def _random_split(value: Any) -> RandomSplit:
    options = _options(value, "split.random", {*_PARTS, "seed"})
    ratios: dict[Part, float] = {}
    for part in _PARTS:
        ratio = options.get(part, 0.)
        require_nonnegative_number(ratio, f"split.random.{part}")
        ratios[part] = float(ratio)
    total = math.fsum(ratios.values())
    if not math.isclose(total, 1., abs_tol=1e-12, rel_tol=0.):
        raise ValueError("split.random ratios must sum to 1")
    seed = options.get("seed", 0)
    require_nonnegative_integer(seed, "split.random.seed")
    return RandomSplit({part: ratio / total for part, ratio in ratios.items()}, seed)


__all__ = ["ManualSplit", "RandomSplit", "group_by_place", "parse_split"]
