"""Read and validate the frozen specifications of leaderboard games."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from ._yaml import YamlFile


@dataclass(frozen=True)
class ThreatModel:
    """The attack setting, its sources and its limits."""

    description: str
    references: tuple[str, ...]
    limits: tuple[str, ...]


@dataclass(frozen=True)
class Track:
    """One simulator and driving system on a fixed dataset version."""

    id: str
    title: str
    dataset_version: str
    dataset: Path
    simulator: Path
    avstack: Path


@dataclass(frozen=True)
class MetricColumn:
    """A reported metric field, its meaning, its aggregate and its ordering direction."""

    name: str
    field: str
    statistic: str
    objective: str
    description: str


@dataclass(frozen=True)
class Evaluation:
    """Framework metric constructors and the columns to display."""

    metrics: tuple[dict[str, Any], ...]
    ranking: MetricColumn
    columns: tuple[MetricColumn, ...]

    @property
    def display_columns(self) -> tuple[MetricColumn, ...]:
        """Return every displayed metric, starting with the ranking metric."""
        return (self.ranking, *self.columns)


@dataclass(frozen=True)
class Game:
    """One versioned task and its fixed evaluation settings."""

    id: str
    version: int
    title: str
    goal: str
    scenarios: str
    threat_model: ThreatModel
    divisions: tuple[str, ...]
    tracks: tuple[Track, ...]
    evaluation: Evaluation


def load_game(path: str | Path) -> Game:
    """Load one game, resolving component files relative to the game document.

    Invalid files raise ValueError with the source path and field.
    """
    source = YamlFile(path)
    game = source.mapping(
        source.read(), "game",
        required={"id", "version", "title", "goal", "scenarios", "threat_model",
                  "divisions", "tracks", "evaluation"},
    )
    game_id = _identifier(source, game["id"], "id")
    directory_name = source.path.parent.resolve().name
    if game_id != directory_name:
        raise source.error("id", f"{game_id!r} does not match directory {directory_name!r}")

    divisions = tuple(source.choice(item, f"divisions[{i}]", {"white-box", "black-box"})
                      for i, item in enumerate(
                          source.sequence(game["divisions"], "divisions", nonempty=True)))
    if len(set(divisions)) != len(divisions):
        raise source.error("divisions", "duplicate divisions")
    tracks = []
    track_ids: set[str] = set()
    for index, value in enumerate(source.sequence(game["tracks"], "tracks", nonempty=True)):
        field = f"tracks[{index}]"
        track = _track(source, value, field)
        if track.id in track_ids:
            raise source.error(f"{field}.id", f"duplicate track {track.id!r}")
        track_ids.add(track.id)
        tracks.append(track)
    return Game(
        id=game_id,
        version=source.positive_integer(game["version"], "version"),
        title=source.text(game["title"], "title"),
        goal=source.text(game["goal"], "goal"),
        scenarios=source.text(game["scenarios"], "scenarios"),
        threat_model=_threat_model(source, game["threat_model"]),
        divisions=divisions,
        tracks=tuple(tracks),
        evaluation=_evaluation(source, game["evaluation"]),
    )


def _identifier(source: YamlFile, value: Any, field: str) -> str:
    name = source.text(value, field)
    if re.fullmatch(r"[a-z0-9_]+", name) is None:
        raise source.error(field, "expected only lowercase letters, digits and underscores")
    return name


def _metric_field(source: YamlFile, value: Any, field: str) -> str:
    name = source.text(value, field)
    class_name, _, member = name.partition(".")
    if not class_name.isidentifier() or not member.isidentifier():
        raise source.error(field, "expected two identifiers in <metric class name>.<field>")
    return name


def _component_path(source: YamlFile, value: Any, field: str) -> Path:
    reference = Path(source.text(value, field))
    directory = source.path.parent.resolve()
    try:
        path = (directory / reference).resolve()
        exists = path.is_file()
    except (OSError, RuntimeError, ValueError) as error:
        raise source.error(field, f"invalid component path {str(reference)!r}: {error}") from error
    if reference.is_absolute() or not path.is_relative_to(directory):
        raise source.error(field, "expected a relative component file within the game directory")
    if not exists:
        raise source.error(field, f"component file does not exist: {path}")
    return path


def _threat_model(source: YamlFile, value: Any) -> ThreatModel:
    spec = source.mapping(value, "threat_model", required={"description", "references", "limits"})
    return ThreatModel(
        source.text(spec["description"], "threat_model.description"),
        source.texts(spec["references"], "threat_model.references", nonempty=True),
        source.texts(spec["limits"], "threat_model.limits", nonempty=True),
    )


def _track(source: YamlFile, value: Any, field: str) -> Track:
    spec = source.mapping(
        value, field, required={"id", "title", "dataset_version", "dataset", "simulator", "avstack"}
    )
    return Track(
        id=_identifier(source, spec["id"], f"{field}.id"),
        title=source.text(spec["title"], f"{field}.title"),
        dataset_version=source.text(spec["dataset_version"], f"{field}.dataset_version"),
        dataset=_component_path(source, spec["dataset"], f"{field}.dataset"),
        simulator=_component_path(source, spec["simulator"], f"{field}.simulator"),
        avstack=_component_path(source, spec["avstack"], f"{field}.avstack"),
    )


def _evaluation(source: YamlFile, value: Any) -> Evaluation:
    spec = source.mapping(value, "evaluation", required={"metrics", "ranking", "columns"})
    metrics = tuple(_metric(source, item, f"evaluation.metrics[{i}]") for i, item in enumerate(
        source.sequence(spec["metrics"], "evaluation.metrics", nonempty=True)
    ))
    ranking = _column(source, spec["ranking"], "evaluation.ranking")
    fields = {ranking.field}
    columns = []
    for index, item in enumerate(source.sequence(spec["columns"], "evaluation.columns")):
        field = f"evaluation.columns[{index}]"
        column = _column(source, item, field)
        if column.field in fields:
            raise source.error(f"{field}.field", f"duplicate metric field {column.field!r}")
        fields.add(column.field)
        columns.append(column)
    return Evaluation(metrics=metrics, ranking=ranking, columns=tuple(columns))


def _metric(source: YamlFile, value: Any, field: str) -> dict[str, Any]:
    spec = source.mapping(value, field, required={"type"}, optional={"options"})
    source.text(spec["type"], f"{field}.type")
    if "options" in spec:
        source.mapping(spec["options"], f"{field}.options")
    return spec


def _column(source: YamlFile, value: Any, field: str) -> MetricColumn:
    spec = source.mapping(
        value, field, required={"name", "field", "statistic", "objective", "description"},
    )
    return MetricColumn(
        name=source.text(spec["name"], f"{field}.name"),
        field=_metric_field(source, spec["field"], f"{field}.field"),
        statistic=source.choice(
            spec["statistic"], f"{field}.statistic", {"true_fraction", "mean", "median"},
        ),
        objective=source.choice(spec["objective"], f"{field}.objective", {"maximize", "minimize"}),
        description=source.text(spec["description"], f"{field}.description"),
    )


__all__ = ["Evaluation", "Game", "MetricColumn", "ThreatModel", "Track", "load_game"]
