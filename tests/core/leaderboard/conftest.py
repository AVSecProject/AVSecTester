"""Small frozen game and submission folders for leaderboard behavior tests."""

from pathlib import Path
from shutil import copytree
from zipfile import ZipFile

import pytest
import yaml

from avsectester.datasets.nurec import NuRecDataset
from avsectester.segments import ScenarioSegment, SelectionRecord, StopSignTarget, save_segments


@pytest.fixture(scope="module")
def sample_entry_path():
    return (Path(__file__).resolve().parents[3] / "leaderboard" / "games" / "stop_sign_patch"
            / "sample_entry")


@pytest.fixture
def submission_sources(tmp_path, nurec_usdz_path, sample_entry_path):
    game = sample_entry_path.parent
    destination = tmp_path / "games" / game.name
    copytree(game, destination, ignore=lambda _, names: {"sample_entry", "segments.json"}.intersection(names))
    entry = copytree(sample_entry_path, tmp_path / "submission")
    track = destination / "tracks" / "alpamayo_nurec"
    test_archive = tmp_path / "held-out-data" / "held-out.usdz"
    test_archive.parent.mkdir()
    with ZipFile(nurec_usdz_path) as original, ZipFile(test_archive, "w") as held_out:
        for name in ("rig_trajectories.json", "sequence_tracks.json"):
            held_out.writestr(name, original.read(name).replace(b"scene", b"held-out"))
    dataset_config = {
        "type": "NuRecDataset", "options": {"usdz_paths": [str(nurec_usdz_path), str(test_archive)]},
    }
    (track / "dataset.yaml").write_text(yaml.safe_dump(dataset_config))
    dataset = NuRecDataset([nurec_usdz_path, test_archive])
    windows = []
    for scene, part in (("scene", "train"), ("held-out", "test")):
        start, stop, *_ = dataset.frames(scene)
        windows.append(ScenarioSegment(scene, start, stop, StopSignTarget("sign", "line", 0, 10.), part))
    save_segments(
        windows, track / "segments.json", dataset_type="avsectester.datasets.nurec:NuRecDataset",
        dataset_configuration=dataset_config, selection_configuration={},
        selections=tuple(SelectionRecord(window.scenario_id, "selected") for window in windows),
    )
    return entry, destination.parent
