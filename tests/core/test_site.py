"""Project website: documentation links, table escapes, leaderboard and homepage media."""

import re
from pathlib import Path

import pytest
import yaml

from scripts.website.hooks import rewrite_repository_links, unescape_table_code_pipes
from scripts.website.leaderboard_page import MARKER, build_game_markdown

ROOT = Path(__file__).resolve().parents[2]
MEDIA = ROOT / "website" / "content" / "assets" / "media"
VIDEO_LIMIT = 4 * 1024 * 1024
MEDIA_LIMIT = 15 * 1024 * 1024
BLOB = "https://github.com/AVSecProject/AVSecTester/blob/v1"
TREE = "https://github.com/AVSecProject/AVSecTester/tree/v1"


def test_links_leaving_docs_point_at_the_repository(tmp_path):
    (tmp_path / "configs").mkdir()
    markdown = "\n".join([
        "[guide](../guides/attacks.md#online-phase) and [top](#overview)",
        "[config](../../configs/x.yaml#L3) and [folder](../../configs)",
        "![figure](../assets/figure.png) and [site](https://example.org/a.md)",
        "[todo](../development/TODO.md#roadmap)",
        "`[code](../../configs/x.yaml)`",
        "```text",
        "[fenced](../../configs/x.yaml)",
        "```",
    ])
    rewritten = rewrite_repository_links(markdown, "docs/examples/README.md", "v1", tmp_path)
    assert rewritten.splitlines() == [
        "[guide](../guides/attacks.md#online-phase) and [top](#overview)",
        f"[config]({BLOB}/configs/x.yaml#L3) and [folder]({TREE}/configs)",
        "![figure](../assets/figure.png) and [site](https://example.org/a.md)",
        f"[todo]({BLOB}/docs/development/TODO.md#roadmap)",
        "`[code](../../configs/x.yaml)`",
        "```text",
        "[fenced](../../configs/x.yaml)",
        "```",
    ]


def test_table_code_pipes_are_unescaped_only_in_table_rows():
    markdown = "\n".join([
        r"| `a \| b` | text \| kept |",
        r"Prose `a \| b` keeps its escape.",
        "```text",
        r"| `fenced \| code` |",
        "```",
    ])
    assert unescape_table_code_pipes(markdown).splitlines() == [
        r"| `a | b` | text \| kept |",
        r"Prose `a \| b` keeps its escape.",
        "```text",
        r"| `fenced \| code` |",
        "```",
    ]


def test_homepage_media_exist_are_referenced_and_fit_the_budget():
    homepage = (ROOT / "website" / "content" / "index.md").read_text(encoding="utf-8")
    referenced = set(re.findall(r"assets/media/([^\s\"')]+)", homepage))
    stored = {path.name for path in MEDIA.iterdir() if path.is_file()}
    assert referenced and referenced == stored
    videos = [path for path in MEDIA.iterdir() if path.suffix == ".mp4"]
    assert videos and all(path.stat().st_size <= VIDEO_LIMIT for path in videos)
    assert sum(path.stat().st_size for path in MEDIA.iterdir()) <= MEDIA_LIMIT


def _write_game(tmp_path, objective, entries):
    directory = tmp_path / "leaderboard"
    game_dir = directory / "games" / "example"
    game_dir.mkdir(parents=True)
    components = {name: f"{name}.yaml" for name in ("dataset", "simulator", "avstack")}
    attacks = {name: f"{name}.yaml" for name in ("clean", "entry")}
    for filename in (*components.values(), *attacks.values()):
        (game_dir / filename).write_text("type: Example\n", encoding="utf-8")
    (game_dir / "segments.json").touch()
    run = {
        **components, "segments": "segments.json", "attacks": attacks,
        "evaluation": {"metrics": [{"type": "ExampleMetric"}]},
        "runs": {
            "parts": ["test"], "seeds": [0], "repeats": 1, "recording": {},
            "treatments": [{"name": name, "attack_name": name} for name in attacks],
        },
    }
    (game_dir / "run.yaml").write_text(yaml.safe_dump(run), encoding="utf-8")
    track = {
        "id": "ranked",
        "title": "Ranked track",
        "dataset_version": "Sample 1",
        "run": "run.yaml",
        "training_avstacks": {division: "avstack.yaml" for division in ("white-box", "black-box")},
    }
    game = {
        "id": "example",
        "version": 2,
        "title": "Example game",
        "goal": "Reach the finish.",
        "threat_model": {
            "description": "Fixed conditions.",
            "references": ["Example reference", "[Linked](https://example.org/a)"],
            "limits": ["One action."],
        },
        "divisions": ["white-box", "black-box"],
        "scenarios": "A single route.",
        "tracks": [
            track,
            {**track, "id": "empty", "title": "Empty track", "dataset_version": "Sample 2"},
        ],
        "evaluation": {
            "ranking": {
                "name": "Score",
                "field": "ExampleMetric.score",
                "statistic": "true_fraction",
                "objective": objective,
                "description": "Fraction of successes.",
            },
            "columns": [{
                "name": "Penalty",
                "field": "ExampleMetric.penalty",
                "statistic": "median",
                "objective": "minimize",
                "description": "Median penalty.",
            }],
        },
    }
    (game_dir / "game.yaml").write_text(yaml.safe_dump(game), encoding="utf-8")
    results_dir = directory / "results"
    results_dir.mkdir()
    results = {"game": "example", "entries": entries}
    (results_dir / "example.yaml").write_text(yaml.safe_dump(results), encoding="utf-8")


def _entry(name, score, penalty, **updates):
    entry = {
        "name": name,
        "authors": ["Example author"],
        "link": None,
        "track": "ranked",
        "division": "white-box",
        "game_version": 2,
        "framework_commit": "a" * 40,
        "dataset_version": "Sample 1",
        "date": "2026-01-01",
        "metrics": {
            "ExampleMetric.score": score, "ExampleMetric.penalty": {"value": penalty, "groups": 5},
        },
    }
    return entry | updates


def _cell(value, shown, groups, *, best=False):
    shown = f"<strong>{shown}</strong>" if best else shown
    return f'<span data-sort-value="{value}">{shown} <span class="lb-groups">({groups})</span></span>'


@pytest.mark.parametrize(
    ("objective", "direction", "arrow", "ranked", "ranks", "best_score"),
    [
        ("maximize", "higher is better", "↑", ("high", "tied", "low"), ("1", "1", "3"), 0.5),
        ("minimize", "lower is better", "↓", ("low", "high", "tied"), ("1", "2", "2"), 0.123441),
    ],
)
def test_leaderboard_game_page_ranks_current_entries(
    tmp_path, objective, direction, arrow, ranked, ranks, best_score,
):
    entries = [
        _entry("Missing score", {"value": None, "groups": 0}, 1),
        _entry("Low <model>", {"value": 0.123441, "groups": 4}, 3),
        _entry("High | reference", {"value": 0.5, "groups": 4}, 2,
               link="https://example.com/entry?a=1&b=2", division="black-box",
               authors=["A. Author", "B. Author"]),
        _entry("Tied", {"value": 0.5, "groups": 4}, 2),
        _entry("Previous version", {"value": 1, "groups": 1}, 0, game_version=1),
    ]
    _write_game(tmp_path, objective, entries)
    rendered = build_game_markdown(tmp_path, "example")

    assert rendered.startswith("# Example game\n\n<p class=\"lb-badges\">")
    assert '<span class="lb-badge">Version 2</span>' in rendered
    assert "**Goal.** Reach the finish." in rendered
    assert "**Threat model.** Fixed conditions." in rendered
    assert "**Limits**\n\n- One action." in rendered
    assert "**Knowledge.** White-box, Black-box." in rendered
    assert "**Scenarios.** A single route." in rendered
    assert "**Tracks.** Ranked track (Sample 1), Empty track (Sample 2)." in rendered
    assert (
        "**Metrics**\n\n"
        f"- **Score** (ranking metric, {direction}). Fraction of successes.\n"
        "- **Penalty** (additional metric, lower is better). Median penalty."
    ) in rendered
    assert "Based on Example reference and [Linked](<https://example.org/a>)." in rendered
    assert "## References" not in rendered
    assert "### Ranked track\n\nDataset: Sample 1.\n\n<div class=\"leaderboard\" markdown=\"1\">" in rendered
    assert (
        '### Empty track\n\nDataset: Sample 2.\n\n<div class="leaderboard"><table><thead><tr>'
        f"<th>#</th><th>Entry</th><th>Knowledge</th><th>Score {arrow}</th><th>Penalty ↓</th>"
        '<th>Date</th></tr></thead><tbody><tr><td class="lb-empty" colspan="6">No entries yet.'
        "</td></tr></tbody></table></div>"
    ) in rendered
    rows = {
        "high": ' | [High &#124; reference](<https://example.com/entry?a=1&amp;b=2>)<br>'
                '<span class="lb-authors">A. Author, B. Author</span> | Black-box | '
                f'{_cell(0.5, "50.0%", 4, best=best_score == 0.5)} | {_cell(2, "2.000", 5)} | '
                "2026-01-01 |",
        "tied": ' | Tied<br><span class="lb-authors">Example author</span> | White-box | '
                f'{_cell(0.5, "50.0%", 4, best=best_score == 0.5)} | {_cell(2, "2.000", 5)} | '
                "2026-01-01 |",
        "low": ' | Low &#60;model&#62;<br><span class="lb-authors">Example author</span> | '
               f'White-box | {_cell(0.123441, "12.3%", 4, best=best_score == 0.123441)} | '
               f'{_cell(3, "3.000", 5)} | 2026-01-01 |',
    }
    lines = [line for line in rendered.splitlines() if line.startswith("|")]
    assert lines == [
        f"| # | Entry | Knowledge | Score {arrow} | Penalty ↓ | Date |",
        "| --- | --- | --- | --- | --- | --- |",
        *(f"| {rank}{rows[name]}" for rank, name in zip(ranks, ranked)),
        '| — | Missing score<br><span class="lb-authors">Example author</span> | White-box | — | '
        f'{_cell(1, "1.000", 5, best=True)} | 2026-01-01 |',
    ]
    assert "Previous version" not in rendered


def test_every_leaderboard_game_has_one_site_page():
    pages = ROOT / "website" / "content" / "leaderboard"
    markers = {}
    for page in pages.glob("*.md"):
        for game_id in MARKER.findall(page.read_text(encoding="utf-8")):
            assert game_id not in markers, game_id
            markers[game_id] = page
    games = {path.parent.name for path in (ROOT / "leaderboard" / "games").glob("*/game.yaml")}
    assert markers.keys() == games
    navigation = (ROOT / "website" / "mkdocs.yml").read_text(encoding="utf-8")
    for page in pages.glob("*.md"):
        assert f"leaderboard/{page.name}" in navigation, page.name
