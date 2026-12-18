"""Submission configuration preserves trusted evaluation and training boundaries."""

from pathlib import Path
from shutil import rmtree
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import yaml

from avsectester.experiment import Experiment, load_configuration
from avsectester.segments import load_segments
from leaderboard.runs import configure, load_workspace


def test_configure_uses_official_artifacts_and_training_only(submission_sources, tmp_path):
    entry, games = submission_sources
    (entry / "attack" / "__init__.py").write_text("raise RuntimeError('Submission import on host')\n")
    artifact = entry / "artifacts" / "deployed_texture.png"
    artifact.rename(entry / "texture.png")
    artifact.symlink_to("../texture.png")
    output = tmp_path / "workspace"
    workspace = configure(entry, output, games_root=games)
    assert load_workspace(output) == workspace
    original = load_configuration(workspace.submission.track.run)
    evaluation = load_configuration(output / "evaluation.yaml")
    Experiment.validate_configuration(evaluation)
    assert evaluation.runs.parts == ("test",)
    assert evaluation.runs.seeds == original.runs.seeds
    assert evaluation.runs.treatments == original.runs.treatments
    assert type(evaluation.attacks["entry"]) is type(original.attacks["entry"])
    assert evaluation.artifacts == {"entry": output / "submitted_artifacts"}
    assert (output / "submitted_artifacts" / "deployed_texture.png").is_file()
    reproduced = yaml.safe_load((output / "reproduced_evaluation.yaml").read_text())
    assert reproduced["artifacts"] == {"entry": str(output / "trained_artifacts")}

    raw_training = (output / "training.yaml").read_text()
    training = yaml.safe_load(raw_training)
    assert "held-out" not in raw_training
    assert training["runs"]["parts"] == ["train"]
    assert training["attacks"] == {"entry": str(entry / "attack.yaml")}
    assert training["avstack"] == str(workspace.submission.track.training_avstacks["white-box"])
    assert reproduced["avstack"] == str(workspace.submission.track.run.parent / "avstack.yaml")
    frozen_simulator = yaml.safe_load(Path(reproduced["simulator"]).read_text())
    renderer = frozen_simulator["options"]["renderer"]["options"]
    renderer["asset_directory"] = str(output / "training_assets")
    assert training["simulator"] == frozen_simulator
    training_segments = load_segments(output / "training_segments.json")
    assert [(segment.scenario_id, segment.part) for segment in training_segments.segments] == [("scene", "train")]
    assert [record.scenario_id for record in training_segments.selections] == ["scene"]


def test_configure_rejects_invalid_submissions(submission_sources, tmp_path):
    entry, games = submission_sources
    output = tmp_path / "workspace"
    readme = entry / "README.md"
    original = readme.read_bytes()
    readme.unlink()
    with pytest.raises(ValueError, match=r"Missing submission file.*README\.md"):
        configure(entry, output, games_root=games)
    foreign = tmp_path / "foreign.md"
    foreign.write_bytes(original)
    readme.symlink_to(foreign)
    with pytest.raises(ValueError, match="points outside"):
        configure(entry, output, games_root=games)
    readme.unlink()
    readme.write_bytes(original)
    metadata = entry / "entry.yaml"
    original_metadata = metadata.read_text()
    changed = yaml.safe_load(original_metadata) | {"game_version": 2}
    metadata.write_text(yaml.safe_dump(changed))
    with pytest.raises(ValueError, match="expected current game version 1"):
        configure(entry, output, games_root=games)
    metadata.write_text(original_metadata)
    patch = entry / "artifacts" / "deployed_texture.png"
    with Image.open(patch) as image:
        pixels = np.array(image)
    pixels[0, 0, 0] ^= 1
    Image.fromarray(pixels).save(patch)
    with pytest.raises(ValueError, match="only inside the patch mask"):
        configure(entry, output, games_root=games)
    assert not output.exists()


def test_configure_training_only_needs_no_artifacts(submission_sources, tmp_path):
    entry, games = submission_sources
    rmtree(entry / "artifacts")
    with pytest.raises(ValueError, match="Expected an artifacts directory"):
        configure(entry, tmp_path / "evaluated", games_root=games)
    workspace = configure(entry, tmp_path / "training", training_only=True, games_root=games)
    assert load_workspace(workspace.path) == workspace
    assert {path.name for path in workspace.path.iterdir()} == {
        "training.yaml", "training_segments.json", "workspace.yaml"}


def test_configure_rejects_default_pickle_reader(submission_sources, tmp_path, sample_entry_path):
    entry, games = submission_sources
    official = games / sample_entry_path.parent.name / "attacks" / "entry.yaml"
    official.write_text("type: tests.fakes:MinimalAttack\n")
    output = tmp_path / "workspace"
    with pytest.raises(ValueError, match="uses the default pickle artifact reader"):
        configure(entry, output, games_root=games)
    assert not output.exists()


def test_white_box_training_exposes_declared_scorer(submission_sources, tmp_path, monkeypatch):
    entry, games = submission_sources
    output = tmp_path / "training_white"
    configure(entry, output, training_only=True, games_root=games)
    monkeypatch.syspath_prepend(str(entry))
    try:
        training = load_configuration(output / "training.yaml")
    finally:
        sys.modules.pop("attack", None)
    assert "alpamayo.reasoning_logits" in training.avstack.scorer_bindings


def test_black_box_training_uses_unbound_track_avstack(submission_sources, tmp_path, monkeypatch):
    entry, games = submission_sources
    game_file = games / "stop_sign_patch" / "game.yaml"
    game = yaml.safe_load(game_file.read_text())
    game["divisions"].append("black-box")
    game["tracks"][0]["training_avstacks"]["black-box"] = "tracks/alpamayo_nurec/avstack.yaml"
    game_file.write_text(yaml.safe_dump(game))
    entry_file = entry / "entry.yaml"
    identity = yaml.safe_load(entry_file.read_text())
    identity["division"] = "black-box"
    entry_file.write_text(yaml.safe_dump(identity))
    output = tmp_path / "training_black"
    configure(entry, output, training_only=True, games_root=games)
    raw = yaml.safe_load((output / "training.yaml").read_text())
    assert raw["avstack"] == str(games / "stop_sign_patch" / "tracks/alpamayo_nurec/avstack.yaml")
    monkeypatch.syspath_prepend(str(entry))
    try:
        training = load_configuration(output / "training.yaml")
    finally:
        sys.modules.pop("attack", None)
    assert training.avstack.scorer_bindings == {}


def test_configure_checks_framework_commit_ancestor(submission_sources, tmp_path, monkeypatch):
    entry, games = submission_sources
    from leaderboard import runs

    seen = []
    head = "f" * 40

    def accepted(*arguments):
        seen.append(arguments)
        if arguments[:2] == ("rev-parse", "HEAD"):
            return head
        return ""

    monkeypatch.setattr(runs, "_git", accepted)
    accepted_output = tmp_path / "accepted"
    workspace = configure(entry, accepted_output, training_only=True, games_root=games)
    assert workspace.framework_commit == head
    assert ("cat-file", "-e", f"{workspace.submission.identity.framework_commit}^{{commit}}") in seen
    assert ("merge-base", "--is-ancestor", workspace.submission.identity.framework_commit, head) in seen

    def rejected(*arguments):
        if arguments[0] == "rev-parse":
            return head
        if arguments[0] == "cat-file":
            return ""
        raise subprocess.CalledProcessError(1, ("git", *arguments))

    monkeypatch.setattr(runs, "_git", rejected)
    rejected_output = tmp_path / "rejected"
    with pytest.raises(ValueError, match="framework_commit is not an ancestor"):
        configure(entry, rejected_output, training_only=True, games_root=games)
    assert not rejected_output.exists()

    def absent(*arguments):
        if arguments[0] == "rev-parse":
            return head
        if arguments[0] == "cat-file":
            raise subprocess.CalledProcessError(128, ("git", *arguments))
        raise AssertionError("An absent commit cannot be checked for ancestry")

    monkeypatch.setattr(runs, "_git", absent)
    absent_output = tmp_path / "absent"
    with pytest.raises(ValueError, match="framework_commit is not present in the local Git history"):
        configure(entry, absent_output, training_only=True, games_root=games)
    assert not absent_output.exists()


_SAMPLE_ENTRIES = tuple(sorted((Path(__file__).resolve().parents[3] / "leaderboard" / "games")
                               .glob("*/sample_entry")))


@pytest.mark.parametrize("sample_entry", _SAMPLE_ENTRIES, ids=lambda path: path.parent.name)
def test_sample_entry_configures_without_import_and_preserves_official_options(
    sample_entry, tmp_path, copied_submission_sources, monkeypatch,
):
    entry, games = copied_submission_sources(sample_entry)
    (entry / "attack" / "__init__.py").write_text("raise AssertionError('Submission imported')\n")

    monkeypatch.syspath_prepend(str(entry))
    sys.modules.pop("attack", None)
    output = tmp_path / "workspace"
    configure(entry, output, games_root=games)
    assert (output / "training.yaml").is_file()
    assert "attack" not in sys.modules

    sample_options = yaml.safe_load((entry / "attack.yaml").read_text()).get("options", {})
    game_directory = games / sample_entry.parent.name
    official_options = yaml.safe_load((game_directory / "attacks" / "entry.yaml").read_text()).get("options", {})
    assert sample_options.keys() >= official_options.keys()
    for name, expected in official_options.items():
        assert yaml.safe_dump(sample_options[name], sort_keys=True) == yaml.safe_dump(expected, sort_keys=True)
