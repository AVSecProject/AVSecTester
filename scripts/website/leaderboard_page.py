"""Render a game's leaderboard page from its validated specification and results.

Each game page under website/content/leaderboard/ holds one ``<!-- leaderboard:game GAME_ID -->``
marker. The MkDocs hook replaces it with the game's badges, one results table per track, the
rules and the references. javascripts/leaderboard-sort.js lets readers rank the tables inside a
``leaderboard`` container by any metric.

Run ``python -m scripts.website.leaderboard_page GAME_ID`` to print a rendered game page.
"""

from __future__ import annotations

import argparse
import re
import sys
from html import escape
from pathlib import Path
from urllib.parse import quote

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
# MkDocs adds only the hook directory to sys.path when loading it by file path.
sys.path.insert(0, str(REPOSITORY_ROOT))

from leaderboard import load_leaderboard
from leaderboard.entries import Entry, Score
from leaderboard.specification import Game, MetricColumn, Track

MARKER = re.compile(r"<!-- leaderboard:game ([a-z0-9_]+) -->")
SUBMISSION_GUIDE = (
    "https://github.com/AVSecProject/AVSecTester/blob/main/leaderboard/README.md"
    "#prepare-a-submission"
)
_MARKDOWN_ESCAPES = str.maketrans({char: f"&#{ord(char)};" for char in r"\`*_[]|<>&"})
_KNOWLEDGE = {"white-box": "White-box", "black-box": "Black-box"}


def _text(value: str) -> str:
    return " ".join(value.split()).translate(_MARKDOWN_ESCAPES)


def _entry_cell(entry: Entry) -> str:
    label = _text(entry.name)
    if entry.link is not None:
        destination = escape(quote(entry.link, safe=":/?#[]@!$&'()*+,;=%"))
        label = f"[{label}](<{destination}>)"
    authors = ", ".join(_text(author) for author in entry.authors)
    return f'{label}<br><span class="lb-authors">{authors}</span>'


def _metric_header(column: MetricColumn) -> str:
    return f"{_text(column.name)} {'↑' if column.objective == 'maximize' else '↓'}"


def _display(column: MetricColumn, value: int | float) -> str:
    if column.statistic == "true_fraction":
        return f"{100 * value:.1f}%"
    return f"{value:z.3f}"


def _best(column: MetricColumn, entries: tuple[Entry, ...]) -> int | float | None:
    """Return the best value of a column when at least two entries can be compared."""
    values = [entry.metrics[column.field].value for entry in entries]
    present = [value for value in values if value is not None]
    if len(present) < 2:
        return None
    return max(present) if column.objective == "maximize" else min(present)


def _metric_cell(column: MetricColumn, score: Score, best: int | float | None) -> str:
    if score.value is None:
        return "—"
    shown = _display(column, score.value)
    if score.value == best:
        shown = f"<strong>{shown}</strong>"
    return (f'<span data-sort-value="{score.value}">{shown} '
            f'<span class="lb-groups">({score.groups})</span></span>')


def _ranked(entries: tuple[Entry, ...], ranking: MetricColumn) -> list[tuple[str, Entry]]:
    """Order entries by the ranking metric with shared ranks for ties and missing values last."""
    def key(entry: Entry) -> tuple[bool, int | float]:
        value = entry.metrics[ranking.field].value
        if value is None:
            return True, 0
        return False, -value if ranking.objective == "maximize" else value

    ordered = sorted(entries, key=key)
    ranked = []
    for position, entry in enumerate(ordered, start=1):
        value = entry.metrics[ranking.field].value
        if value is None:
            rank = "—"
        elif position > 1 and ordered[position - 2].metrics[ranking.field].value == value:
            rank = ranked[-1][0]
        else:
            rank = str(position)
        ranked.append((rank, entry))
    return ranked


def _empty_table(header: list[str]) -> str:
    """Return an HTML table whose single body row says that no entry exists."""
    cells = "".join(f"<th>{cell}</th>" for cell in header)
    return (f"<table><thead><tr>{cells}</tr></thead><tbody><tr>"
            f'<td class="lb-empty" colspan="{len(header)}">No entries yet.</td>'
            "</tr></tbody></table>")


def _table(game: Game, entries: tuple[Entry, ...]) -> str:
    """Return a track's results table, with a knowledge column for games with two divisions."""
    columns = game.evaluation.display_columns
    knowledge = len(game.divisions) > 1
    header = ["#", "Entry", *(["Knowledge"] if knowledge else []),
              *map(_metric_header, columns), "Date"]
    if not entries:
        return f'<div class="leaderboard">{_empty_table(header)}</div>'
    rows = [header, ["---"] * len(header)]
    best = {column.field: _best(column, entries) for column in columns}
    for rank, entry in _ranked(entries, game.evaluation.ranking):
        rows.append([
            rank,
            _entry_cell(entry),
            *([_KNOWLEDGE[entry.division]] if knowledge else []),
            *(_metric_cell(column, entry.metrics[column.field], best[column.field])
              for column in columns),
            entry.date.isoformat(),
        ])
    table = "\n".join("| " + " | ".join(row) + " |" for row in rows)
    return f'<div class="leaderboard" markdown="1">\n\n{table}\n\n</div>'


def _track_section(game: Game, track: Track, entries: tuple[Entry, ...]) -> str:
    current = tuple(
        entry for entry in entries
        if entry.track == track.id and entry.game_version == game.version
    )
    return "\n\n".join([
        f"### {_text(track.title)}",
        f"Dataset: {_text(track.dataset_version)}.",
        _table(game, current),
    ])


def _badges(game: Game) -> str:
    badges = [f"Version {game.version}", *(_KNOWLEDGE[item] for item in game.divisions)]
    spans = "".join(f'<span class="lb-badge">{escape(badge)}</span>' for badge in badges)
    return f'<p class="lb-badges">{spans}</p>'


def _bullets(items: tuple[str, ...]) -> str:
    return "\n".join(f"- {_text(item)}" for item in items)


def _reference(value: str) -> str:
    """Return a reference as Markdown. ``[text](URL)`` stays a link."""
    link = re.fullmatch(r"\[([^\]]+)\]\((https?://[^\s<>]+)\)", value.strip())
    return _text(value) if link is None else f"[{_text(link[1])}](<{link[2]}>)"


def _references(items: tuple[str, ...]) -> str:
    """Join references as "A, B and C"."""
    *others, last = map(_reference, items)
    return f"{', '.join(others)} and {last}" if others else last


def _metric_definitions(game: Game) -> str:
    lines = []
    for column in game.evaluation.display_columns:
        role = "ranking metric" if column == game.evaluation.ranking else "additional metric"
        direction = "higher is better" if column.objective == "maximize" else "lower is better"
        lines.append(f"- **{_text(column.name)}** ({role}, {direction}). {_text(column.description)}")
    return "\n".join(lines)


def render_game(game: Game, entries: tuple[Entry, ...]) -> str:
    """Render one game page as Markdown."""
    threat = game.threat_model
    tracks = ", ".join(
        f"{_text(track.title)} ({_text(track.dataset_version)})" for track in game.tracks
    )
    knowledge = ", ".join(_KNOWLEDGE[item] for item in game.divisions)
    sections = [
        f"# {_text(game.title)}",
        _badges(game),
        "## Leaderboard",
        f"Entries are ranked by **{_text(game.evaluation.ranking.name)}**. Select a metric heading "
        "to rank by that metric. The number in parentheses counts the test groups with a value. "
        "The best value of each metric is in bold.",
        *(_track_section(game, track, entries) for track in game.tracks),
        "## Rules",
        f"**Goal.** {_text(game.goal)}",
        f"**Threat model.** {_text(threat.description)} Based on {_references(threat.references)}.",
        f"**Limits**\n\n{_bullets(threat.limits)}",
        f"**Knowledge.** {knowledge}.",
        f"**Scenarios.** {_text(game.scenarios)}",
        f"**Tracks.** {tracks}.",
        f"**Metrics**\n\n{_metric_definitions(game)}",
        "The [general rules](rules.md) apply to every game.",
        "## Submit an entry",
        f"Prepare the entry as described in [Prepare a submission](<{SUBMISSION_GUIDE}>).",
    ]
    return "\n\n".join(sections)


def build_game_markdown(repo_root: Path | str, game_id: str) -> str:
    """Load the leaderboard data and render one game page."""
    for game, entries in load_leaderboard(Path(repo_root) / "leaderboard"):
        if game.id == game_id:
            return render_game(game, entries)
    raise ValueError(f"No leaderboard game {game_id!r}")


def on_page_markdown(markdown: str, *, page, config, files) -> str:  # noqa: ARG001
    return MARKER.sub(lambda match: build_game_markdown(REPOSITORY_ROOT, match.group(1)), markdown)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print a leaderboard game page's Markdown as the project site renders it."
    )
    parser.add_argument("game_id", help="Game ID, the directory name below leaderboard/games")
    print(build_game_markdown(REPOSITORY_ROOT, parser.parse_args().game_id))


if __name__ == "__main__":
    main()
