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

    rejected = tmp_path / "rejected"
    readme = entry / "README.md"
    contents = readme.read_bytes()
    readme.unlink()
    foreign = tmp_path / "foreign.md"
    foreign.write_bytes(contents)
    readme.symlink_to(foreign)
    with pytest.raises(ValueError, match="points outside"):
        configure(entry, rejected, games_root=games)
    readme.unlink()
    readme.write_bytes(contents)
    with Image.open(artifact) as image:
        pixels = np.array(image)
    pixels[0, 0, 0] ^= 1
    Image.fromarray(pixels).save(artifact)
    with pytest.raises(ValueError, match="only inside the patch mask"):
        configure(entry, rejected, games_root=games)
    official = workspace.submission.game_file.parent / "attacks" / "entry.yaml"
    official.write_text("type: tests.fakes:MinimalAttack\n")
    with pytest.raises(ValueError, match="uses the default pickle artifact reader"):
        configure(entry, rejected, games_root=games)
    assert not rejected.exists()


def test_configure_training_only_needs_no_artifacts(submission_sources, tmp_path):
    entry, games = submission_sources
    rmtree(entry / "artifacts")
    with pytest.raises(ValueError, match="Expected an artifacts directory"):
        configure(entry, tmp_path / "evaluated", games_root=games)
    workspace = configure(entry, tmp_path / "training", training_only=True, games_root=games)
    assert load_workspace(workspace.path) == workspace
    assert {path.name for path in workspace.path.iterdir()} == {
        "training.yaml", "training_segments.json", "workspace.yaml"}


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
    # Git's environment points configure at a temporary framework history, so the checkout
    # receives no commits.
    history = tmp_path / "framework"
    history.mkdir()
    monkeypatch.setenv("GIT_DIR", str(history / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(history))

    def git(*arguments, **options):
        author = ("-c", "user.name=Test", "-c", "user.email=test@example.invalid")
        return subprocess.check_output(["git", *author, *arguments], text=True, **options).strip()

    git("init", "-q")
    tree = git("mktree", input="")
    submitted = git("commit-tree", "-m", "Submitted", tree)
    unrelated = git("commit-tree", "-m", "Unrelated", tree)
    head = git("commit-tree", "-p", submitted, "-m", "Head", tree)
    git("update-ref", "HEAD", head)
    identity_file = entry / "entry.yaml"
    identity = yaml.safe_load(identity_file.read_text())

    identity_file.write_text(yaml.safe_dump(identity | {"framework_commit": submitted}))
    workspace = configure(entry, tmp_path / "accepted", training_only=True, games_root=games)
    assert workspace.framework_commit == head

    rejected = tmp_path / "rejected"
    identity_file.write_text(yaml.safe_dump(identity | {"framework_commit": unrelated}))
    with pytest.raises(ValueError, match="framework_commit is not an ancestor"):
        configure(entry, rejected, training_only=True, games_root=games)
    identity_file.write_text(yaml.safe_dump(identity | {"framework_commit": "0" * 40}))
    with pytest.raises(ValueError, match="framework_commit is not present in the local Git history"):
        configure(entry, rejected, training_only=True, games_root=games)
    assert not rejected.exists()


def test_carla_training_contains_only_training_scenarios(copied_submission_sources, tmp_path):
    sample = Path(__file__).resolve().parents[3] / "leaderboard/games/physical_object_trajectory/sample_entry"
    entry, games = copied_submission_sources(sample)
    output = tmp_path / "workspace"
    workspace = configure(entry, output, games_root=games)
    frozen = load_segments(workspace.submission.track.run.parent / "segments.json").segments
    training = yaml.safe_load((output / "training.yaml").read_text())
    segments = load_segments(output / "training_segments.json").segments
    scenarios = {segment.scenario_id for segment in segments}
    assert scenarios == {segment.scenario_id for segment in frozen if segment.part == "train"}
    assert training["dataset"]["options"]["recipes"].keys() == scenarios
    assert Path(training["dataset"]["options"]["map_directory"]).is_absolute()
    reproduced = yaml.safe_load((output / "reproduced_evaluation.yaml").read_text())
    assert reproduced["artifacts"] == {"entry": str(output / "training/attacks/entry/artifacts")}

    (entry / "artifacts" / "maneuver.json").write_text('{"times_s": [0, 1]}')
    with pytest.raises(ValueError, match="must contain exactly"):
        configure(entry, tmp_path / "rejected", games_root=games)


_SAMPLE_ENTRIES = tuple(sorted((Path(__file__).resolve().parents[3] / "leaderboard" / "games")
                               .glob("*/sample_entry")))


@pytest.mark.parametrize("sample_entry", _SAMPLE_ENTRIES, ids=lambda path: path.parent.name)
def test_sample_entry_configures_and_preserves_official_options(
    sample_entry, tmp_path, copied_submission_sources,
):
    entry, games = copied_submission_sources(sample_entry)
    output = tmp_path / "workspace"
    configure(entry, output, games_root=games)
    assert (output / "training.yaml").is_file()

    sample_options = yaml.safe_load((entry / "attack.yaml").read_text()).get("options", {})
    game_directory = games / sample_entry.parent.name
    official_options = yaml.safe_load((game_directory / "attacks" / "entry.yaml").read_text()).get("options", {})
    assert sample_options.keys() >= official_options.keys()
    for name, expected in official_options.items():
        assert yaml.safe_dump(sample_options[name], sort_keys=True) == yaml.safe_dump(expected, sort_keys=True)
