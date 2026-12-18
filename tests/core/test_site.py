"""Project website: documentation links, table escapes, leaderboard and homepage media."""

import re
from pathlib import Path

import pytest
import yaml

from scripts.website.hooks import rewrite_repository_links, unescape_table_code_pipes
from scripts.website.leaderboard_page import build_markdown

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


@pytest.mark.parametrize(
    ("objective", "direction", "arrow", "ranked"),
    [
        ("maximize", "higher is better", "↑", ("high", "low")),
        ("minimize", "lower is better", "↓", ("low", "high")),
    ],
)
def test_leaderboard_renders_current_entries(tmp_path, objective, direction, arrow, ranked):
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
            "references": ["Example reference"],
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
                "statistic": "mean",
                "objective": objective,
                "description": "Average score.",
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
    default_entry = {
        "authors": ["Example author"],
        "link": None,
        "track": "ranked",
        "division": "white-box",
        "baseline": False,
        "game_version": 2,
        "framework_commit": "a" * 40,
        "dataset_version": "Sample 1",
        "date": "2026-01-01",
    }
    entries = [
        {
            **default_entry,
            "name": "Missing score",
            "metrics": {"ExampleMetric.score": {"value": None, "groups": 0}, "ExampleMetric.penalty": {"value": 1, "groups": 5}},
        },
        {
            **default_entry,
            "name": "Low <model>",
            "metrics": {"ExampleMetric.score": {"value": 0.123441, "groups": 4}, "ExampleMetric.penalty": {"value": 3, "groups": 5}},
        },
        {
            **default_entry,
            "name": "High | reference",
            "link": "https://example.com/entry?a=1&b=2",
            "baseline": True,
            "division": "black-box",
            "metrics": {"ExampleMetric.score": {"value": 0.123442, "groups": 4}, "ExampleMetric.penalty": {"value": 2, "groups": 5}},
        },
        {**default_entry, "name": "Previous version", "game_version": 1, "metrics": {}},
    ]
    results_dir = directory / "results"
    results_dir.mkdir()
    results_path = results_dir / "example.yaml"
    results = {"game": "example", "entries": entries}
    results_path.write_text(yaml.safe_dump(results), encoding="utf-8")

    rendered = build_markdown(tmp_path)
    definitions = (
        "**Metrics**\n\n"
        f"- **Score** (ranking metric, {direction}). Average score.\n"
        "- **Penalty** (additional metric, lower is better). Median penalty."
    )
    assert rendered.startswith('<div class="leaderboard" markdown="1">\n')
    assert rendered.endswith("\n</div>")
    assert "### Example game (version 2)" in rendered
    assert "**Goal.** Reach the finish." in rendered
    assert "**Threat model.** Fixed conditions." in rendered
    assert "- Example reference" in rendered
    assert "- One action." in rendered
    assert "**Divisions.** white-box, black-box" in rendered
    assert "**Scenarios.** A single route." in rendered
    assert definitions in rendered
    assert "#### Ranked track\n\n**Dataset version.** Sample 1" in rendered
    assert "#### Empty track\n\n**Dataset version.** Sample 2\n\n_No entries yet._" in rendered
    rows = [line for line in rendered.splitlines() if line.startswith("|")]
    entry_rows = {
        "high": '| [High &#124; reference](<https://example.com/entry?a=1&amp;b=2>) '
                '(baseline) | black-box | <span data-sort-value="0.123442">0.1234 (4)</span> | '
                '<span data-sort-value="2">2.0000 (5)</span> | 2026-01-01 |',
        "low": '| Low &#60;model&#62; | white-box | '
               '<span data-sort-value="0.123441">0.1234 (4)</span> | '
               '<span data-sort-value="3">3.0000 (5)</span> | 2026-01-01 |',
    }
    assert rows == [
        f"| Entry | Division | Score {arrow} | Penalty ↓ | Date |",
        "| --- | --- | --- | --- | --- |",
        *(entry_rows[name] for name in ranked),
        '| Missing score | white-box | — | <span data-sort-value="1">1.0000 (5)</span> | 2026-01-01 |',
    ]

    results["entries"] = []
    results_path.write_text(yaml.safe_dump(results), encoding="utf-8")
    empty = build_markdown(tmp_path)
    assert definitions in empty
    assert "#### Ranked track\n\n**Dataset version.** Sample 1\n\n_No entries yet._" in empty
