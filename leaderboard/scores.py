"""Read complete evaluations and summarize the game's leaderboard columns."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
import json
from pathlib import Path
from typing import Any

from avsectester.experiment import load_configuration

from .entries import Score
from .runs import load_workspace
from .specification import MetricColumn


@dataclass(frozen=True)
class Result:
    """Scores keyed by metric field and the entry to publish for the submitted artifacts."""

    columns: tuple[MetricColumn, ...]
    test_groups: int
    submitted: dict[str, Score]
    reproduced: dict[str, Score] | None
    entry: dict[str, Any]
    uncommitted_changes: bool


def _read_scores(output: Path, expected: set[tuple[int, str, int, int]],
                 columns: tuple[MetricColumn, ...]) -> dict[str, Score]:
    """Read the framework's entry statistics after checking that every frozen group completed."""
    path = output / "evaluation" / "report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    groups = [(group["segment_index"], group["scenario_id"], group["seed"], group.get("repeat", 0))
              for group in report["groups"]]
    if len(groups) != len(expected) or set(groups) != expected:
        raise ValueError(f"{path}: the evaluated groups differ from the game's {len(expected)} test groups")
    treatments = {summary["treatment"]: summary for summary in report["treatment_summaries"]}
    for name in ("clean", "entry"):
        if name not in treatments or treatments[name]["groups"] != len(expected):
            raise ValueError(f"{path}: {name} has incomplete or failed runs")
    if report["metric_errors"]:
        raise ValueError(f"{path}: the evaluation has metric errors")
    scores = {}
    for column in columns:
        statistics = treatments["entry"]["metrics"].get(column.field)
        if statistics is None or statistics["count"] and column.statistic not in statistics:
            raise ValueError(f"{path}: {column.field} has no {column.statistic}")
        scores[column.field] = Score(statistics.get(column.statistic), statistics["count"])
    return scores


def report(directory: str | Path) -> Result:
    """Check both evaluations against the frozen game and create a result entry."""
    workspace = load_workspace(directory)
    submission = workspace.submission
    runs = load_configuration(submission.track.run)
    expected = {(index, segment.scenario_id, seed, repeat)
                for index, segment in runs.execution_segments()
                for seed in runs.runs.seeds for repeat in range(runs.runs.repeats)}
    columns = submission.game.evaluation.display_columns
    submitted = _read_scores(workspace.path / "evaluation", expected, columns)
    reproduced = workspace.path / "reproduced_evaluation"
    identity = submission.identity
    entry = {
        "name": identity.name, "authors": list(identity.authors), "link": identity.link,
        "track": identity.track, "division": identity.division, "baseline": False,
        "game_version": identity.game_version, "framework_commit": workspace.framework_commit,
        "dataset_version": submission.track.dataset_version, "date": date.today().isoformat(),
        "metrics": {field: asdict(score) for field, score in submitted.items()},
    }
    return Result(columns, len(expected), submitted,
                  _read_scores(reproduced, expected, columns) if reproduced.exists() else None, entry,
                  workspace.uncommitted_changes)


__all__ = ["Result", "report"]
