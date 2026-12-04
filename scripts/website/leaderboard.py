"""Render the Leaderboard page from game specs and committed result docs.

Reads each game in ``leaderboard/games/`` and its result doc in ``website/leaderboard/`` and
renders one Markdown table per game, with one sortable column per game metric. The MkDocs
``on_page_markdown`` hook replaces the ``<!-- leaderboard:render -->`` marker on the Leaderboard
page with that Markdown; the table is made click-to-sort by ``javascripts/tablesort.js``.
``build_markdown`` is pure so it can be run without MkDocs:

    python -m scripts.website.leaderboard        # prints the rendered Markdown
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

MARKER = "<!-- leaderboard:render -->"


def _format(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _load_dir(directory: Path) -> dict[str, dict]:
    docs = {}
    if directory.is_dir():
        for path in sorted(directory.glob("*.yaml")):
            docs[path.stem] = yaml.safe_load(path.read_text())
    return docs


def _header(spec: dict) -> str:
    name = spec.get("name", spec["metric"])
    return f"{name} {'↑' if spec.get('objective', 'maximize') == 'maximize' else '↓'}"


def _table(game: dict, result: dict) -> str:
    metrics = game.get("metrics", [])
    names = [m.get("name", m["metric"]) for m in metrics]
    entries = list(result.get("entries", []))
    if not entries:
        return "_No submissions yet._"
    # Default order: by the first metric, in its objective's direction. Any column is then
    # re-sortable client-side.
    if metrics:
        first = metrics[0]
        key = first.get("name", first["metric"])
        entries.sort(key=lambda e: (e.get("metrics", {}).get(key) is None,
                                    e.get("metrics", {}).get(key, 0)),
                     reverse=(first.get("objective", "maximize") == "maximize"))
    header = ["Submission", *[_header(m) for m in metrics], "n", "Date"]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for entry in entries:
        label = entry.get("name", "—")
        link = entry.get("link")
        submission = f"[{label}]({link})" if link else label
        values = entry.get("metrics", {})
        row = [submission, *[_format(values.get(n)) for n in names],
               _format(entry.get("n")), _format(entry.get("date"))]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def build_markdown(repo_root: Path | str) -> str:
    repo = Path(repo_root)
    games = _load_dir(repo / "leaderboard" / "games")
    results = {doc["game"]: doc for doc in _load_dir(repo / "website" / "leaderboard").values()
               if isinstance(doc, dict) and "game" in doc}
    if not games:
        return "_No games defined yet._"
    blocks = []
    for game_id, spec in games.items():
        game = spec.get("game", {})
        ident = game.get("id", game_id)
        description = (game.get("description") or "").strip()
        block = f"### {game.get('title', ident)}\n\n"
        if description:
            block += f"{description}\n\n"
        block += (f"*{game.get('role', 'attack')} game · click a metric to rank by it, best "
                  "first (↑ higher is better, ↓ lower is better).*\n\n"
                  f"{_table(spec, results.get(ident, {}))}\n")
        blocks.append(block)
    return "\n".join(blocks)


# --- MkDocs hook ---
def on_page_markdown(markdown: str, *, page, config, files) -> str:  # noqa: ARG001
    if MARKER not in markdown:
        return markdown
    repo_root = Path(config["docs_dir"]).resolve().parents[1]  # <repo>/website/content -> <repo>
    return markdown.replace(MARKER, build_markdown(repo_root))


def main() -> None:
    argparse.ArgumentParser(
        description="Print the Leaderboard page Markdown as the project site renders it.").parse_args()
    print(build_markdown(Path(__file__).resolve().parents[2]))


if __name__ == "__main__":
    main()
