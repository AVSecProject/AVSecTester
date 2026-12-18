"""Published entries are validated against the corresponding game."""

from datetime import date
from pathlib import Path
import re
from shutil import copytree

import pytest
import yaml

from leaderboard import load_leaderboard
from leaderboard.entries import Score, load_entries
from leaderboard.specification import Evaluation, Game, MetricColumn, ThreatModel, Track


ROOT = Path(__file__).resolve().parents[3] / "leaderboard"


def test_load_entries(tmp_path):
    game = Game(
        id="arcade",
        version=2,
        title="Arcade",
        goal="Complete the route.",
        scenarios="Closed course.",
        threat_model=ThreatModel(
            "Course constraints.", ("Course handbook.",), ("Stay in the marked lanes.",),
        ),
        divisions=("white-box",),
        tracks=(Track("track_one", "Track one", "Sample 1", Path("run.yaml"),
                      {"white-box": Path("avstack.yaml")}),),
        evaluation=Evaluation(
            MetricColumn(
                "Success", "Safety.success", "true_fraction", "maximize",
                "Fraction of successful attempts.",
            ),
            (MetricColumn("Braking", "Safety.brake_onset", "mean", "minimize",
                          "Time to first braking."),),
        ),
    )
    path = tmp_path / "arcade.yaml"
    entry = {
        "name": "Sample entry",
        "authors": ["Sample author"],
        "link": "https://example.com/research",
        "track": "track_one",
        "division": "white-box",
        "baseline": False,
        "game_version": 2,
        "framework_commit": "f" * 40,
        "dataset_version": "Sample 1",
        "date": date(2026, 12, 11),
        "metrics": {"Safety.success": {"value": 0.5, "groups": 4}, "Safety.brake_onset": {"value": None, "groups": 0}},
    }
    historical = entry | {
        "game_version": 1, "date": "2026-12-10", "dataset_version": "Sample 0",
        "link": None, "metrics": {"Historical.result": {"value": 3, "groups": 1}},
    }
    path.write_text(yaml.safe_dump({"game": game.id, "entries": [entry, historical]}))

    current, previous = load_entries(path, game)
    assert current.authors == ("Sample author",)
    assert current.link == "https://example.com/research"
    assert current.date == date(2026, 12, 11)
    assert current.metrics == {"Safety.success": Score(0.5, 4), "Safety.brake_onset": Score(None, 0)}
    assert previous.link is None
    assert previous.date == date(2026, 12, 10)
    assert previous.dataset_version == "Sample 0"
    assert previous.metrics == {"Historical.result": Score(3, 1)}

    def reject(match, **updates):
        path.write_text(yaml.safe_dump({"game": game.id, "entries": [entry | updates]}))
        with pytest.raises(ValueError, match=rf"arcade\.yaml: entries\[0\]{match}"):
            load_entries(path, game)

    reject(": unknown fields.*unknown", unknown=True)
    reject(r"\.track: unknown value", track="absent")
    reject(r"\.division: unknown value", division="black-box")
    reject(r"\.game_version: 3 exceeds current version 2", game_version=3)
    reject(r"\.dataset_version: expected 'Sample 1' for track 'track_one'",
           dataset_version="Sample 0")
    reject(r"\.authors: expected a nonempty list", authors=[])
    reject(r"\.link: expected an absolute http or https URL", link="javascript:alert(1)")
    reject(r"\.link: expected an absolute http or https URL", link="/research")
    success, braking = {"value": 0.5, "groups": 4}, {"value": None, "groups": 0}
    reject(r"\.metrics: fields do not match current version", metrics={"Safety.other": success})
    for invalid, message in (
        ({"value": True, "groups": 4}, "value: expected a finite number or null"),
        ({"value": 0.5, "groups": 0}, "groups: expected the number of test groups"),
        ({"value": 0.5}, "missing required fields.*groups"),
    ):
        reject(rf"\.metrics\.Safety\.success.*{message}",
               metrics={"Safety.success": invalid, "Safety.brake_onset": braking})
    reject(r"\.metrics\.Safety\.brake onset: expected two identifiers",
           metrics={"Safety.success": success, "Safety.brake onset": braking})
    path.write_text(yaml.safe_dump({"game": game.id, "entries": [entry, entry]}))
    with pytest.raises(ValueError, match=r"entries\[1\]\.name: duplicate entry 'Sample entry'"):
        load_entries(path, game)


def test_load_leaderboard(tmp_path):
    copytree(ROOT / "games", tmp_path / "games")
    copytree(ROOT / "results", tmp_path / "results")
    pairs = load_leaderboard(tmp_path)
    assert pairs
    for game, entries in pairs:
        assert entries == load_entries(tmp_path / "results" / f"{game.id}.yaml", game)

    game, _ = pairs[0]
    paired = tmp_path / "results" / f"{game.id}.yaml"
    contents = paired.read_bytes()
    paired.unlink()
    with pytest.raises(ValueError, match=rf"Missing results file {re.escape(str(paired))}"):
        load_leaderboard(tmp_path)
    paired.write_bytes(contents)

    extra = tmp_path / "results" / "orphan_game.yaml"
    extra.write_text("game: orphan_game\nentries: []\n")
    with pytest.raises(ValueError, match=rf"Unexpected results file {re.escape(str(extra))}"):
        load_leaderboard(tmp_path)
