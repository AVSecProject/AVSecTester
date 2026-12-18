"""The game loader validates specifications and their framework compatibility."""

from pathlib import Path

import pytest
import yaml

from avsectester.experiment import Experiment, load_configuration
from leaderboard import load_leaderboard
from leaderboard.specification import load_game


ROOT = Path(__file__).resolve().parents[3] / "leaderboard"


def test_load_game(tmp_path):
    directory = tmp_path / "arcade"
    directory.mkdir()
    path = directory / "game.yaml"
    for name in ("dataset", "simulator", "avstack", "clean", "entry"):
        (directory / f"{name}.yaml").write_text("type: Example\n")
    white_avstack = directory / "avstack_white.yaml"
    white_avstack.write_text(
        "type: Example\nbindings:\n  type: example:scorer_adapter\n"
    )
    (directory / "segments.json").touch()
    run = {
        "dataset": "dataset.yaml", "simulator": "simulator.yaml", "avstack": "avstack.yaml",
        "segments": "segments.json", "attacks": {"clean": "clean.yaml", "entry": "entry.yaml"},
        "evaluation": {"metrics": [{"type": "Safety", "options": {"limit": 4}}]},
        "runs": {
            "parts": ["test"], "seeds": [0], "repeats": 1, "recording": {},
            "treatments": [{"name": name, "attack_name": name} for name in ("clean", "entry")],
        },
    }
    run_path = directory / "run.yaml"
    run_path.write_text(yaml.safe_dump(run))
    track = {
        "id": "track_one",
        "title": "Track one",
        "dataset_version": "Sample 1",
        "run": "run.yaml",
        "training_avstacks": {
            "white-box": white_avstack.name,
            "black-box": "avstack.yaml",
        },
    }
    ranking = {
        "name": "Success", "field": "Safety.success",
        "statistic": "true_fraction", "objective": "maximize",
        "description": "Fraction of successful attempts.",
    }
    evaluation = {
        "ranking": ranking,
        "columns": [],
    }
    threat_model = {
        "description": "Course constraints.",
        "references": ["Course handbook."],
        "limits": ["Stay in the marked lanes."],
    }
    specification = {
        "id": "arcade",
        "version": 2,
        "title": "Arcade",
        "goal": "Complete the route.",
        "scenarios": "Closed course.",
        "threat_model": threat_model,
        "divisions": ["white-box", "black-box"],
        "tracks": [track],
        "evaluation": evaluation,
    }
    path.write_text(yaml.safe_dump(specification))
    game = load_game(path)

    assert game.id == "arcade"
    assert game.version == 2
    assert game.tracks[0].run == run_path
    assert game.tracks[0].training_avstacks == {
        "white-box": white_avstack,
        "black-box": directory / "avstack.yaml",
    }
    assert [column.field for column in game.evaluation.display_columns] == ["Safety.success"]
    assert game.evaluation.ranking.description == "Fraction of successful attempts."

    def reject(match, **updates):
        path.write_text(yaml.safe_dump(specification | updates))
        with pytest.raises(ValueError, match=rf"game\.yaml: {match}"):
            load_game(path)

    reject("game: unknown fields.*unknown", unknown=True)
    reject("id:.*does not match directory", id="different")
    reject(r"divisions\[0\]: unknown value", divisions=["gray-box"])
    reject(r"threat_model\.references: expected a nonempty list",
           threat_model=threat_model | {"references": []})
    reject(r"threat_model\.limits: expected a nonempty list",
           threat_model=threat_model | {"limits": []})
    reject(r"tracks\[0\]\.id: expected only lowercase",
           tracks=[track | {"id": "Track-One"}])
    reject(r"tracks\[0\]\.run: component file does not exist",
           tracks=[track | {"run": "missing.yaml"}])
    (tmp_path / "external.yaml").touch()
    reject(r"tracks\[0\]\.run: expected a relative component file within the game directory",
           tracks=[track | {"run": "../external.yaml"}])
    reject(r"tracks\[0\]\.training_avstacks: missing required fields.*black-box",
           tracks=[track | {"training_avstacks": {"white-box": white_avstack.name}}])
    reject(r"tracks\[0\]\.training_avstacks: unknown fields.*gray-box",
           tracks=[track | {"training_avstacks": track["training_avstacks"] | {
               "gray-box": "avstack.yaml",
           }}])
    reject(r"tracks\[0\]\.training_avstacks\.white-box: expected a relative component file",
           tracks=[track | {"training_avstacks": track["training_avstacks"] | {
               "white-box": "../external.yaml",
           }}])
    different_avstack = directory / "avstack_different.yaml"
    different_avstack.write_text("type: Different\n")
    reject(r"tracks\[0\]\.training_avstacks\.white-box: training avstack must match",
           tracks=[track | {"training_avstacks": track["training_avstacks"] | {
               "white-box": different_avstack.name,
           }}])
    reject(r"tracks\[0\]\.training_avstacks\.black-box: black-box training avstack "
           r"must not declare bindings",
           tracks=[track | {"training_avstacks": track["training_avstacks"] | {
               "black-box": white_avstack.name,
           }}])
    another_directory = directory / "other"
    another_directory.mkdir()
    (another_directory / "avstack.yaml").write_text("type: Example\n")
    reject(r"tracks\[0\]\.training_avstacks\.white-box: expected a file beside",
           tracks=[track | {"training_avstacks": track["training_avstacks"] | {
               "white-box": "other/avstack.yaml",
           }}])
    reject(r"tracks\[1\]\.id: duplicate track", tracks=[track, track])
    reject(r"evaluation: unknown fields.*metrics", evaluation=evaluation | {"metrics": []})
    reject(r"evaluation\.ranking\.field: expected two identifiers",
           evaluation=evaluation | {"ranking": ranking | {"field": "Safety.brake onset (s)"}})
    reject(r"evaluation\.ranking\.statistic: unknown value",
           evaluation=evaluation | {"ranking": ranking | {"statistic": "sum"}})
    reject(r"evaluation\.columns\[0\]\.field: duplicate metric field",
           evaluation=evaluation | {"columns": [ranking]})
    reject(r"evaluation\.ranking: missing required fields.*description",
           evaluation=evaluation | {
               "ranking": {key: value for key, value in ranking.items() if key != "description"},
           })
    valid_yaml = yaml.safe_dump(specification)
    path.write_text(valid_yaml + "title: Duplicate\n")
    with pytest.raises(ValueError, match=r"(?s)game\.yaml: YAML: .*duplicate mapping key 'title'"):
        load_game(path)
    path.write_text("<<: {version: 2}\n" + valid_yaml)
    with pytest.raises(ValueError, match=r"(?s)game\.yaml: YAML: .*constructor.*merge"):
        load_game(path)
    path.write_text(valid_yaml)
    run_path.write_text(yaml.safe_dump(run | {"simulator": "../external.yaml"}))
    with pytest.raises(ValueError, match=r"run\.yaml: simulator: .*within the game directory"):
        load_game(path)


def test_bundled_game_tracks_match_framework():
    leaderboard = load_leaderboard(ROOT)
    assert leaderboard
    for game, _ in leaderboard:
        for track in game.tracks:
            config = load_configuration(track.run)
            Experiment.validate_configuration(config)
            metrics = config.evaluation.metrics
            assert metrics is not None
            for column in game.evaluation.display_columns:
                class_name, field = column.field.split(".", 1)
                matches = [metric for metric in metrics if type(metric).__name__ == class_name]
                context_name = f"{game.id}, {track.id}, {column.field}"
                assert len(matches) == 1, context_name
                assert field in matches[0].describe().fields, context_name
