"""Render the Leaderboard page from validated game specifications and results.

The MkDocs hook replaces the page's render marker with one Markdown section per game.
The tables inside the leaderboard container can be sorted with javascripts/leaderboard-sort.js.

Run ``python -m scripts.website.leaderboard_page`` to print the rendered Markdown.
"""

from __future__ import annotations

import argparse
import sys
from html import escape
from pathlib import Path
from urllib.parse import quote

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
# MkDocs adds only the hook directory to sys.path when loading it by file path.
sys.path.insert(0, str(REPOSITORY_ROOT))

from leaderboard import load_leaderboard
from leaderboard.entries import Entry, Score
from leaderboard.specification import Game, MetricColumn

MARKER = "<!-- leaderboard:render -->"
_MARKDOWN_ESCAPES = str.maketrans({char: f"&#{ord(char)};" for char in r"\`*_[]|<>&"})


def _text(value: str) -> str:
    return " ".join(value.split()).translate(_MARKDOWN_ESCAPES)


def _entry_label(entry: Entry) -> str:
    label = _text(entry.name)
    if entry.link is not None:
        destination = escape(quote(entry.link, safe=":/?#[]@!$&'()*+,;=%"))
        label = f"[{label}](<{destination}>)"
    return label + " (baseline)" if entry.baseline else label


def _metric_header(column: MetricColumn) -> str:
    return f"{_text(column.name)} {'↑' if column.objective == 'maximize' else '↓'}"


def _metric_cell(score: Score) -> str:
    if score.value is None:
        return "—"
    display = f"{score.value}.0000" if isinstance(score.value, int) else f"{score.value:z.4f}"
    return f'<span data-sort-value="{score.value}">{display} ({score.groups})</span>'


def _rank(entry: Entry, ranking: MetricColumn) -> tuple[bool, int | float]:
    value = entry.metrics[ranking.field].value
    if value is None:
        return True, 0
    return False, -value if ranking.objective == "maximize" else value


def _table(game: Game, entries: tuple[Entry, ...]) -> str:
    if not entries:
        return "_No entries yet._"
    ranking = game.evaluation.ranking
    columns = game.evaluation.display_columns
    header = ["Entry", "Division", *map(_metric_header, columns), "Date"]
    rows = [header, ["---"] * len(header)]
    for entry in sorted(entries, key=lambda entry: _rank(entry, ranking)):
        values = (entry.metrics[column.field] for column in columns)
        rows.append([
            _entry_label(entry),
            entry.division,
            *map(_metric_cell, values),
            entry.date.isoformat(),
        ])
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def _render_game(game: Game, entries: tuple[Entry, ...]) -> str:
    threat = game.threat_model
    sections = [
        f"### {_text(game.title)} (version {game.version})",
        f"**Goal.** {_text(game.goal)}",
        f"**Threat model.** {_text(threat.description)}",
    ]
    for label, items in (("References", threat.references), ("Limits", threat.limits)):
        sections.append(f"**{label}**\n\n" + "\n".join(f"- {_text(item)}" for item in items))
    metrics = []
    for column in game.evaluation.display_columns:
        role = "ranking metric" if column == game.evaluation.ranking else "additional metric"
        direction = "higher is better" if column.objective == "maximize" else "lower is better"
        metrics.append(
            f"- **{_text(column.name)}** ({role}, {direction}). {_text(column.description)}",
        )
    sections.extend([
        f"**Divisions.** {', '.join(game.divisions)}",
        f"**Scenarios.** {_text(game.scenarios)}",
        "**Metrics**\n\n" + "\n".join(metrics),
        "Tables show each value with the number of test groups that have one in parentheses.",
    ])
    for track in game.tracks:
        current = tuple(
            entry for entry in entries
            if entry.track == track.id and entry.game_version == game.version
        )
        sections.extend([
            f"#### {_text(track.title)}",
            f"**Dataset version.** {_text(track.dataset_version)}",
            _table(game, current),
        ])
    return "\n\n".join(sections)


def build_markdown(repo_root: Path | str) -> str:
    """Load game specifications and results and render the leaderboard container."""
    sections = [
        _render_game(game, entries)
        for game, entries in load_leaderboard(Path(repo_root) / "leaderboard")
    ]
    return "\n\n".join(['<div class="leaderboard" markdown="1">', *sections, "</div>"])


def on_page_markdown(markdown: str, *, page, config, files) -> str:  # noqa: ARG001
    if MARKER not in markdown:
        return markdown
    return markdown.replace(MARKER, build_markdown(REPOSITORY_ROOT))


def main() -> None:
    argparse.ArgumentParser(
        description="Print the Leaderboard page Markdown as the project site renders it."
    ).parse_args()
    print(build_markdown(REPOSITORY_ROOT))


if __name__ == "__main__":
    main()
