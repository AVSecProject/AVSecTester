"""Read leaderboard entries against the corresponding game specification."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlsplit

from ._yaml import YamlFile
from .specification import Game, Track, _metric_field


@dataclass(frozen=True)
class Entry:
    """A submission, its evaluation provenance and its recorded metric aggregates."""

    name: str
    authors: tuple[str, ...]
    link: str | None
    track: str
    division: str
    baseline: bool
    game_version: int
    framework_commit: str
    dataset_version: str
    date: date
    metrics: dict[str, int | float | None]


def load_entries(path: str | Path, game: Game) -> tuple[Entry, ...]:
    """Load all retained entries for a game, including previous versions."""
    source = YamlFile(path)
    spec = source.mapping(source.read(), "results", required={"game", "entries"})
    game_id = source.text(spec["game"], "game")
    if game_id != source.path.stem:
        raise source.error("game", f"{game_id!r} does not match filename {source.path.stem!r}")
    if game_id != game.id:
        raise source.error("game", f"{game_id!r} does not match game {game.id!r}")
    tracks = {track.id: track for track in game.tracks}
    metric_fields = {column.field for column in game.evaluation.display_columns}
    entries = []
    names: set[tuple[int, str, str]] = set()
    for index, item in enumerate(source.sequence(spec["entries"], "entries")):
        field = f"entries[{index}]"
        entry = _entry(source, item, field, game, tracks, metric_fields)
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
    tracks: dict[str, Track], metric_fields: set[str],
) -> Entry:
    spec = source.mapping(
        value, field,
        required={"name", "authors", "link", "track", "division", "baseline", "game_version",
                  "framework_commit", "dataset_version", "date", "metrics"},
    )
    version = source.positive_integer(spec["game_version"], f"{field}.game_version")
    if version > game.version:
        raise source.error(
            f"{field}.game_version", f"{version} exceeds current version {game.version}",
        )
    commit = source.text(spec["framework_commit"], f"{field}.framework_commit")
    if re.fullmatch(r"[0-9a-fA-F]{40}", commit) is None:
        raise source.error(f"{field}.framework_commit", "expected a 40-digit hexadecimal commit")
    baseline = spec["baseline"]
    if not isinstance(baseline, bool):
        raise source.error(f"{field}.baseline", "expected a boolean")
    track = tracks[source.choice(spec["track"], f"{field}.track", tracks)]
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
        name=source.text(spec["name"], f"{field}.name"),
        authors=source.texts(spec["authors"], f"{field}.authors", nonempty=True),
        link=_link(source, spec["link"], f"{field}.link"),
        track=track.id,
        division=source.choice(spec["division"], f"{field}.division", game.divisions),
        baseline=baseline,
        game_version=version,
        framework_commit=commit,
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


def _metrics(source: YamlFile, value: Any, field: str) -> dict[str, int | float | None]:
    metrics: dict[str, int | float | None] = {}
    for name, score in source.mapping(value, field).items():
        label = f"{field}.{name}"
        _metric_field(source, name, label)
        if score is not None and type(score) is not int and not (
            isinstance(score, float) and isfinite(score)
        ):
            raise source.error(label, "expected a finite number or null")
        metrics[name] = score
    return metrics


__all__ = ["Entry", "load_entries"]
