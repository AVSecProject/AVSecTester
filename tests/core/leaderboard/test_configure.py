"""Submission configuration preserves trusted evaluation and training boundaries."""

from pathlib import Path
from shutil import rmtree
import sys

import numpy as np
from PIL import Image
import pytest
import yaml

from avsectester.attack import OfflineContext
from avsectester.execution.services import ClosedLoopServices
from avsectester.experiment import Experiment, load_configuration
from avsectester.segments import load_segments
from leaderboard.runs import configure, load_workspace
from leaderboard.specification import load_game, load_track_run
from tests.fakes import MemoryDataset, MemorySimulator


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
    assert training["avstack"] == reproduced["avstack"]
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


def test_sample_entry_matches_its_artifact_and_the_official_deployment(
    tmp_path, sample_entry_path, monkeypatch,
):
    game_directory = sample_entry_path.parent
    track = load_game(game_directory / "game.yaml").tracks[0]
    run = load_track_run(track, game_directory)
    run["attacks"]["clean"] = str(sample_entry_path / "attack.yaml")
    monkeypatch.syspath_prepend(sample_entry_path)
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    try:
        attacks = load_configuration(run).attacks
    finally:
        sys.modules.pop("attack", None)
    sample, official = attacks["clean"], attacks["entry"]
    for option in ("harmonizer", "offset_m", "width_scale", "face_orientation", "face_size"):
        assert getattr(sample, option) == getattr(official, option)
    np.testing.assert_array_equal(sample.mask, official.mask)
    with ClosedLoopServices(MemoryDataset(), MemorySimulator()) as services:
        sample.save_artifacts(sample.run_offline(OfflineContext(services, ())), tmp_path)
    np.testing.assert_array_equal(official.load_artifacts(tmp_path),
                                  official.load_artifacts(sample_entry_path / "artifacts"))
