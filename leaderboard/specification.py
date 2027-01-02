"""Read and validate the frozen specifications of leaderboard games."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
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
    run: Path
    training_avstacks: Mapping[str, Path]
    training_part: str = "train"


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
    """Ranking and other columns displayed from the experiment report."""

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

    def track(self, track_id: str) -> Track:
        """Return one of the game's tracks."""
        return next(track for track in self.tracks if track.id == track_id)


def load_game(path: str | Path) -> Game:
    """Load one game and verify the paths to its frozen configurations.

    Invalid files raise ValueError with the source path and field.
    """
    source = YamlFile(path)
    game = source.mapping(
        source.read(), "game",
        required={"id", "version", "title", "goal", "scenarios", "threat_model",
                  "divisions", "tracks", "evaluation"},
    )
    game_id = source.identifier(game["id"], "id")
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
        track = _track(source, value, field, divisions)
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


def parse_metric_field(source: YamlFile, value: Any, field: str) -> str:
    """Read a ``<MetricClass>.<field>`` reference."""
    name = source.text(value, field)
    class_name, _, member = name.partition(".")
    if not class_name.isidentifier() or not member.isidentifier():
        raise source.error(field, "expected two identifiers in <metric class name>.<field>")
    return name


def _component_path(source: YamlFile, value: Any, field: str, game_directory: Path) -> Path:
    reference = Path(source.text(value, field))
    try:
        path = (source.path.parent / reference).resolve()
        exists = path.is_file()
    except (OSError, RuntimeError, ValueError) as error:
        raise source.error(field, f"invalid component path {str(reference)!r}: {error}") from error
    if reference.is_absolute() or not path.is_relative_to(game_directory):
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


def _same_yaml(left: Any, right: Any) -> bool:
    """Compare parsed YAML values without equating booleans and numbers."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _same_yaml(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _same_yaml(a, b) for a, b in zip(left, right)
        )
    return bool(left == right)


def _track(source: YamlFile, value: Any, field: str, divisions: tuple[str, ...]) -> Track:
    spec = source.mapping(
        value, field, required={"id", "title", "dataset_version", "run", "training_avstacks"},
        optional={"training_part"},
    )
    game_directory = source.path.parent.resolve()
    run_path = _component_path(source, spec["run"], f"{field}.run", game_directory)
    run = load_track_run(run_path, game_directory)
    avstack_path = Path(run["avstack"])
    avstack_source = YamlFile(avstack_path)
    reference = avstack_source.mapping(avstack_source.read(), "avstack")
    reference_without_bindings = {key: value for key, value in reference.items() if key != "bindings"}
    declarations = source.mapping(
        spec["training_avstacks"], f"{field}.training_avstacks", required=set(divisions),
    )
    training = {}
    for division, value in declarations.items():
        training_field = f"{field}.training_avstacks.{division}"
        path = _component_path(source, value, training_field, game_directory)
        if path.parent != avstack_path.parent:
            raise source.error(training_field, "expected a file beside the track avstack")
        training_source = YamlFile(path)
        component = training_source.mapping(training_source.read(), "avstack")
        if division == "black-box" and "bindings" in component:
            raise source.error(training_field, "black-box training avstack must not declare bindings")
        without_bindings = {key: item for key, item in component.items() if key != "bindings"}
        if not _same_yaml(without_bindings, reference_without_bindings):
            raise source.error(training_field, "training avstack must match the track avstack outside bindings")
        training[division] = path
    return Track(
        id=source.identifier(spec["id"], f"{field}.id"),
        title=source.text(spec["title"], f"{field}.title"),
        dataset_version=source.text(spec["dataset_version"], f"{field}.dataset_version"),
        run=run_path,
        training_avstacks=training,
        training_part=source.choice(
            spec.get("training_part", "train"), f"{field}.training_part", {"train", "test"}),
    )


def load_track_run(run_file: Path, game_directory: Path) -> dict[str, Any]:
    """Read a frozen track run with absolute paths to its game-owned declarations."""
    source = YamlFile(run_file)
    components = ("dataset", "simulator", "avstack", "segments")
    specification = source.mapping(
        source.read(), "run",
        required={*components, "attacks", "evaluation", "runs"}, optional={"device", "hooks"},
    )
    directory = game_directory.resolve()
    for field in components:
        specification[field] = str(_component_path(source, specification[field], field, directory))
    attacks = source.mapping(specification["attacks"], "attacks", required={"clean", "entry"})
    for name, value in attacks.items():
        attacks[name] = str(_component_path(source, value, f"attacks.{name}", directory))
    evaluation = source.mapping(specification["evaluation"], "evaluation", required={"metrics"})
    metrics = source.sequence(evaluation["metrics"], "evaluation.metrics", nonempty=True)
    for index, value in enumerate(metrics):
        field = f"evaluation.metrics[{index}]"
        if isinstance(value, str):
            metrics[index] = str(_component_path(source, value, field, directory))
        else:
            metric = source.mapping(value, field, required={"type"}, optional={"options"})
            source.text(metric["type"], f"{field}.type")
    avstack_source = YamlFile(specification["avstack"])
    avstack = avstack_source.mapping(avstack_source.read(), "avstack")
    pipeline = avstack.get("observation_pipeline")
    if isinstance(pipeline, str):
        _component_path(avstack_source, pipeline, "observation_pipeline", directory)
    _check_runs(source, specification["runs"])
    return specification


def _check_runs(source: YamlFile, value: Any) -> None:
    """Require the test part with one clean and one entry treatment."""
    runs = source.mapping(
        value, "runs", required={"parts", "treatments", "seeds", "repeats", "recording"},
        optional={"decision_steps", "environment", "strict", "timing"},
    )
    if runs["parts"] != ["test"]:
        raise source.error("runs.parts", "expected only the test part")
    treatments = []
    for index, item in enumerate(source.sequence(runs["treatments"], "runs.treatments")):
        spec = source.mapping(item, f"runs.treatments[{index}]", required={"name", "attack_name"},
                              optional={"environment"})
        treatments.append((spec["name"], spec["attack_name"]))
    if treatments != [("clean", "clean"), ("entry", "entry")]:
        raise source.error("runs.treatments", "expected clean and entry with their corresponding attacks")


def _evaluation(source: YamlFile, value: Any) -> Evaluation:
    spec = source.mapping(value, "evaluation", required={"ranking", "columns"})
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
    return Evaluation(ranking=ranking, columns=tuple(columns))


def _column(source: YamlFile, value: Any, field: str) -> MetricColumn:
    spec = source.mapping(
        value, field, required={"name", "field", "statistic", "objective", "description"},
    )
    return MetricColumn(
        name=source.text(spec["name"], f"{field}.name"),
        field=parse_metric_field(source, spec["field"], f"{field}.field"),
        statistic=source.choice(
            spec["statistic"], f"{field}.statistic", {"true_fraction", "mean", "median"},
        ),
        objective=source.choice(spec["objective"], f"{field}.objective", {"maximize", "minimize"}),
        description=source.text(spec["description"], f"{field}.description"),
    )


__all__ = ["Evaluation", "Game", "MetricColumn", "ThreatModel", "Track", "load_game", "load_track_run",
           "parse_metric_field"]
