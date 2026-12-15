"""Run a selector, partition complete scenarios and save the result."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import math
from pathlib import Path
from random import Random
from typing import Any, get_args

from avsectester.closed_loop.environment import validate_environment
from avsectester.closed_loop.simulators.base import DeploymentPlan, Simulator, UnsupportedStartError
from avsectester.closed_loop.timing import HistoryRequirement, TimingConfiguration
from avsectester.datasets import Dataset
from avsectester.execution.services import ClosedLoopServices
from avsectester.segments import (
    Part, ScenarioSegment, SegmentFile, SelectionRecord, load_segments, save_segments,
    validate_segments,
)
from avsectester.validation import require_nonnegative_integer, require_nonnegative_number

from .base import SegmentSelector, SelectionView

_PARTS: tuple[Part, ...] = get_args(Part)


def _options(value: Any, field: str, keys: set[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{field} must be a mapping with string keys")
    if extra := value.keys() - keys:
        raise ValueError(f"Unknown {field} fields {sorted(extra)}")
    return value


def _manual(value: Any, scenarios: set[str]) -> dict[str, Part]:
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


def _ratios(value: Any) -> tuple[dict[Part, float], int]:
    options = _options(value, "split.random", {*_PARTS, "seed"})
    ratios = {}
    for part in _PARTS:
        ratio = options.get(part, 0.)
        require_nonnegative_number(ratio, f"split.random.{part}")
        ratios[part] = float(ratio)
    total = math.fsum(ratios.values())
    if not math.isclose(total, 1., abs_tol=1e-12, rel_tol=0.):
        raise ValueError("split.random ratios must sum to 1")
    seed = options.get("seed", 0)
    require_nonnegative_integer(seed, "split.random.seed")
    return {part: ratio / total for part, ratio in ratios.items()}, seed


def _random_parts(
    selected: Sequence[str], ratios: Mapping[Part, float], seed: int,
) -> dict[str, Part]:
    targets = {part: ratios[part] * len(selected) for part in _PARTS}
    counts = {part: math.floor(targets[part]) for part in _PARTS}
    remainder_order = sorted(_PARTS, key=lambda part: -(targets[part] - counts[part]))
    for part in remainder_order[:len(selected) - sum(counts.values())]:
        counts[part] += 1
    shuffled = list(selected)
    Random(seed).shuffle(shuffled)
    assignments: dict[str, Part] = {}
    offset = 0
    for part in _PARTS:
        if ratios[part] > 0 and counts[part] == 0:
            raise ValueError(f"split.random.{part} has a positive ratio but no selected scenarios")
        end = offset + counts[part]
        assignments.update((scenario_id, part) for scenario_id in shuffled[offset:end])
        offset = end
    return assignments


def _select_scenario(
    services: ClosedLoopServices, selector: SegmentSelector, scenario_id: str, seed: int,
    history: HistoryRequirement, environment: Mapping[str, Any], deployment: DeploymentPlan,
) -> tuple[tuple[ScenarioSegment, ...], SelectionRecord]:
    with services.session(seed) as scope:
        view = SelectionView(
            scenario_id, scope, history=history, environment=environment, deployment=deployment,
        )
        accepted = []
        try:
            segments = validate_segments(selector.select(view))
            for segment in segments:
                if segment.scenario_id != scenario_id or segment.part is not None:
                    raise ValueError("selector must return unpartitioned segments for this scenario")
                services.dataset.decision_window(scenario_id, segment.start, segment.decision_steps)
                services.dataset.checked_frame(scenario_id, segment.stop)
                start = services.dataset.scenario_start(scenario_id, segment.start)
                try:
                    services.simulator.validate_start_timing(start, services.timing)
                    services.simulator.validate_startup(start, services.timing.force_gt_duration_us)
                except UnsupportedStartError as error:
                    view.record_reason(f"Segment at position {segment.start.position} cannot start: {error}")
                    continue
                accepted.append(segment)
        except Exception as error:
            raise ValueError(f"Selection failed for scenario {scenario_id!r}. "
                             f"{type(error).__name__}: {error}") from error
        reasons = view._summary()
    record = SelectionRecord(
        scenario_id, "selected" if accepted else "no_segments",
        reasons or (() if accepted else ("The selector returned no eligible windows",)),
    )
    return tuple(accepted), record


def select_segments(
    dataset: Dataset, simulator: Simulator, selector: SegmentSelector, output: str | Path, *,
    dataset_configuration: Mapping[str, Any], selection_configuration: Mapping[str, Any],
    split: Mapping[str, Any] | None = None, seed: int = 0,
    timing: TimingConfiguration = TimingConfiguration(),
    history: HistoryRequirement = HistoryRequirement(), deployment_ticks: int = 0,
    environment: Mapping[str, Any] | None = None,
) -> SegmentFile:
    """Select, partition and save windows without starting a driving system.

    A selector returns exact dataset references and leaves part unset. The simulator checks
    each candidate start before partitioning. A manual split skips unlisted scenarios.
    The output must not exist.
    """
    destination = Path(output)
    if destination.exists():
        raise FileExistsError(f"Segment file already exists: {destination}")
    require_nonnegative_integer(seed, "selection seed")
    environment = validate_environment({} if environment is None else environment, simulator)
    description = dict(selection_configuration)
    if "split" in description and description["split"] != split:
        raise ValueError("The selection description's split differs from the applied split")
    scenarios = tuple(scenario.id for scenario in dataset.scenarios())
    if len(scenarios) != len(set(scenarios)):
        raise ValueError("Dataset returned duplicate scenario IDs")
    options = {} if split is None else _options(split, "split", {"random", "manual"})
    if split is not None and len(options) != 1:
        raise ValueError("split requires exactly one of random or manual")
    if split is not None:
        description["split"] = dict(options)
    manual = _manual(options["manual"], set(scenarios)) if "manual" in options else None
    random = _ratios(options["random"]) if "random" in options else None

    selected: list[ScenarioSegment] = []
    records: list[SelectionRecord] = []
    deployment = DeploymentPlan(deployment_ticks)
    with ClosedLoopServices(dataset, simulator, timing=timing) as services:
        for scenario_id in scenarios:
            if manual is not None and scenario_id not in manual:
                records.append(SelectionRecord(scenario_id, "skipped", ("Not listed in the manual split",)))
                continue
            segments, record = _select_scenario(
                services, selector, scenario_id, seed, history, environment, deployment,
            )
            selected.extend(segments)
            records.append(record)

    chosen = tuple(dict.fromkeys(segment.scenario_id for segment in selected))
    if manual is not None:
        recorded_parts = {manual[scenario_id] for scenario_id in chosen}
        for part in dict.fromkeys(manual.values()):
            if part not in recorded_parts:
                raise ValueError(f"split.manual.{part} has listed scenarios but no selected segments")
        assigned = manual
    else:
        assigned = _random_parts(chosen, *random) if random is not None else {}
    partitioned = [replace(segment, part=assigned.get(segment.scenario_id)) for segment in selected]
    dataset_type = f"{type(dataset).__module__}:{type(dataset).__qualname__}"
    save_segments(partitioned, destination, dataset_type=dataset_type,
                  dataset_configuration=dataset_configuration,
                  selection_configuration=description, selections=records)
    return load_segments(destination)


__all__ = ["select_segments"]
