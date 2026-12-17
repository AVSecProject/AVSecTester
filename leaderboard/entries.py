"""Read leaderboard entries against the corresponding game specification."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from datetime import date
from math import isfinite
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlsplit

from ._yaml import YamlFile
from .specification import Game, parse_metric_field


@dataclass(frozen=True)
class Score:
    """An aggregated metric value and the number of test groups that have one."""

    value: int | float | None
    groups: int


@dataclass(frozen=True)
class EntryIdentity:
    """The metadata shared by a submission and its published result.

    ``framework_commit`` is the commit that a submission was developed with, or the commit that
    produced a result.
    """

    name: str
    authors: tuple[str, ...]
    link: str | None
    track: str
    division: str
    game_version: int
    framework_commit: str


@dataclass(frozen=True)
class Entry(EntryIdentity):
    """A submission, its evaluation provenance and its recorded metric aggregates."""

    baseline: bool
    dataset_version: str
    date: date
    metrics: dict[str, Score]


ENTRY_IDENTITY_FIELDS = frozenset(item.name for item in fields(EntryIdentity))


def parse_entry_identity(source: YamlFile, spec: dict[str, Any], field: str, game: Game) -> EntryIdentity:
    """Parse the metadata common to submissions and result entries."""
    def label(name: str) -> str:
        return f"{field}.{name}" if field else name

    commit = source.text(spec["framework_commit"], label("framework_commit"))
    if re.fullmatch(r"[0-9a-fA-F]{40}", commit) is None:
        raise source.error(label("framework_commit"), "expected a 40-digit hexadecimal commit")
    return EntryIdentity(
        name=source.text(spec["name"], label("name")),
        authors=source.texts(spec["authors"], label("authors"), nonempty=True),
        link=_link(source, spec["link"], label("link")),
        track=source.choice(spec["track"], label("track"), {track.id for track in game.tracks}),
        division=source.choice(spec["division"], label("division"), game.divisions),
        game_version=source.positive_integer(spec["game_version"], label("game_version")),
        framework_commit=commit,
    )


def load_entries(path: str | Path, game: Game) -> tuple[Entry, ...]:
    """Load all retained entries for a game, including previous versions."""
    source = YamlFile(path)
    spec = source.mapping(source.read(), "results", required={"game", "entries"})
    game_id = source.text(spec["game"], "game")
    if game_id != source.path.stem:
        raise source.error("game", f"{game_id!r} does not match filename {source.path.stem!r}")
    if game_id != game.id:
        raise source.error("game", f"{game_id!r} does not match game {game.id!r}")
    metric_fields = {column.field for column in game.evaluation.display_columns}
    entries = []
    names: set[tuple[int, str, str]] = set()
    for index, item in enumerate(source.sequence(spec["entries"], "entries")):
        field = f"entries[{index}]"
        entry = _entry(source, item, field, game, metric_fields)
        key = (entry.game_version, entry.track, entry.name)
        if key in names:
            raise source.error(
                f"{field}.name",
                f"duplicate entry {entry.name!r} for track {entry.track!r} version {entry.game_version}",
            )
        names.add(key)
        entries.append(entry)
    return tuple(entries)


def _entry(
    source: YamlFile, value: Any, field: str, game: Game,
    metric_fields: set[str],
) -> Entry:
    spec = source.mapping(
        value, field,
        required={*ENTRY_IDENTITY_FIELDS, "baseline", "dataset_version", "date", "metrics"},
    )
    identity = parse_entry_identity(source, spec, field, game)
    version = identity.game_version
    if version > game.version:
        raise source.error(
            f"{field}.game_version", f"{version} exceeds current version {game.version}",
        )
    baseline = spec["baseline"]
    if not isinstance(baseline, bool):
        raise source.error(f"{field}.baseline", "expected a boolean")
    track = game.track(identity.track)
    dataset_version = source.text(spec["dataset_version"], f"{field}.dataset_version")
    if version == game.version and dataset_version != track.dataset_version:
        raise source.error(
            f"{field}.dataset_version", f"expected {track.dataset_version!r} for track {track.id!r}",
        )
    metrics = _metrics(source, spec["metrics"], f"{field}.metrics")
    if version == game.version and metrics.keys() != metric_fields:
        missing = sorted(metric_fields - metrics.keys())
        unexpected = sorted(metrics.keys() - metric_fields)
        raise source.error(
            f"{field}.metrics",
            f"fields do not match current version, missing {missing}, unexpected {unexpected}",
        )
    return Entry(
        **asdict(identity),
        baseline=baseline,
        dataset_version=dataset_version,
        date=_date(source, spec["date"], f"{field}.date"),
        metrics=metrics,
    )


def _link(source: YamlFile, value: Any, field: str) -> str | None:
    if value is None:
        return None
    link = source.text(value, field)
    message = "expected an absolute http or https URL or null"
    if not link.isprintable() or any(character.isspace() for character in link) or "\\" in link:
        raise source.error(field, message)
    try:
        parsed = urlsplit(link)
        _ = parsed.port
    except ValueError as error:
        raise source.error(field, message) from error
    if parsed.scheme not in {"http", "https"} or parsed.hostname is None:
        raise source.error(field, message)
    return link


def _date(source: YamlFile, value: Any, field: str) -> date:
    if type(value) is date:
        return value
    text = source.text(value, field)
    try:
        parsed = date.fromisoformat(text)
    except ValueError as error:
        raise source.error(field, "expected a calendar date in YYYY-MM-DD format") from error
    if parsed.isoformat() != text:
        raise source.error(field, "expected a calendar date in YYYY-MM-DD format")
    return parsed


def _metrics(source: YamlFile, value: Any, field: str) -> dict[str, Score]:
    metrics: dict[str, Score] = {}
    for name, item in source.mapping(value, field).items():
        label = f"{field}.{name}"
        parse_metric_field(source, name, label)
        score = source.mapping(item, label, required={"value", "groups"})
        number, groups = score["value"], score["groups"]
        if number is not None and type(number) is not int and not (
            isinstance(number, float) and isfinite(number)
        ):
            raise source.error(f"{label}.value", "expected a finite number or null")
        if type(groups) is not int or groups < 0 or (groups == 0) != (number is None):
            raise source.error(f"{label}.groups", "expected the number of test groups with a value")
        metrics[name] = Score(number, groups)
    return metrics


__all__ = ["ENTRY_IDENTITY_FIELDS", "Entry", "EntryIdentity", "Score", "load_entries", "parse_entry_identity"]
