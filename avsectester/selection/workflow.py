"""Run a selector, partition complete scenarios and save the result."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from avsectester.closed_loop.environment import validate_environment
from avsectester.closed_loop.simulators.base import DeploymentPlan, Simulator, UnsupportedStartError
from avsectester.closed_loop.timing import HistoryRequirement, TimingConfiguration
from avsectester.datasets import Dataset
from avsectester.execution.services import ClosedLoopServices
from avsectester.segments import (
    ScenarioSegment, SegmentFile, SelectionRecord, load_segments, save_segments, validate_segments,
)
from avsectester.validation import require_nonnegative_integer

from .base import SegmentSelector, SelectionView
from .partition import ManualSplit, group_by_place, parse_split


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
    Scenarios recorded at the same place on Earth must share a part.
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
    partition = None
    if split is not None:
        partition = parse_split(split, set(scenarios))
        description["split"] = dict(split)

    selected: list[ScenarioSegment] = []
    records: list[SelectionRecord] = []
    deployment = DeploymentPlan(deployment_ticks)
    with ClosedLoopServices(dataset, simulator, timing=timing) as services:
        for scenario_id in scenarios:
            if isinstance(partition, ManualSplit) and scenario_id not in partition.parts:
                records.append(SelectionRecord(scenario_id, "skipped", ("Not listed in the manual split",)))
                continue
            segments, record = _select_scenario(
                services, selector, scenario_id, seed, history, environment, deployment,
            )
            selected.extend(segments)
            records.append(record)

    assigned = {} if partition is None else partition.assign(group_by_place(dataset, selected))
    partitioned = [replace(segment, part=assigned.get(segment.scenario_id)) for segment in selected]
    dataset_type = f"{type(dataset).__module__}:{type(dataset).__qualname__}"
    save_segments(partitioned, destination, dataset_type=dataset_type,
                  dataset_configuration=dataset_configuration,
                  selection_configuration=description, selections=records)
    return load_segments(destination)


__all__ = ["select_segments"]
