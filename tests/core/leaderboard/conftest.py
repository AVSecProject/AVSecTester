"""Small frozen game and submission folders for leaderboard behavior tests."""

from pathlib import Path
from shutil import copytree
import subprocess
from zipfile import ZipFile

import pytest
import yaml

from avsectester.datasets.implemented.nurec import NuRecDataset
from avsectester.segments import ScenarioSegment, SelectionRecord, StopSignTarget, load_segments, save_segments
from leaderboard.specification import load_game, load_track_run


ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def sample_entry_path():
    return ROOT / "leaderboard" / "games" / "stop_sign_patch" / "sample_entry"


@pytest.fixture
def copied_submission_sources(tmp_path, nurec_usdz_path):
    def copy(sample_entry_path, *, target=None):
        game = sample_entry_path.parent
        destination = tmp_path / "games" / game.name
        copytree(game, destination, ignore=lambda _, names: {"sample_entry"}.intersection(names))
        entry = copytree(sample_entry_path, tmp_path / "submission")
        identity_file = entry / "entry.yaml"
        identity = yaml.safe_load(identity_file.read_text())
        identity["framework_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
        ).strip()
        identity_file.write_text(yaml.safe_dump(identity))
        track = load_game(destination / "game.yaml").track(identity["track"])
        run = load_track_run(track.run, destination)
        if yaml.safe_load(Path(run["dataset"]).read_text())["type"] != "NuRecDataset":
            return entry, destination.parent  # CARLA scenarios need no recorded scene archives.

        held_out = tmp_path / "held-out-data" / "held-out.usdz"
        held_out.parent.mkdir()
        with ZipFile(nurec_usdz_path) as original, ZipFile(held_out, "w") as archive:
            for name in ("rig_trajectories.json", "sequence_tracks.json"):
                archive.writestr(name, original.read(name).replace(b"scene", b"held-out"))
        dataset_config = {
            "type": "NuRecDataset", "options": {"usdz_paths": [str(nurec_usdz_path), str(held_out)]},
        }
        Path(run["dataset"]).write_text(yaml.safe_dump(dataset_config))
        dataset = NuRecDataset([nurec_usdz_path, held_out])
        segments = []
        for scene, part in (("scene", "train"), ("held-out", "test")):
            start, stop, *_ = dataset.frames(scene)
            segments.append(ScenarioSegment(scene, start, stop, target, part))
        segment_file = Path(run["segments"])
        source = load_segments(segment_file)
        segment_file.unlink()
        save_segments(
            segments, segment_file, dataset_type=source.dataset_type,
            dataset_configuration=dataset_config, selection_configuration={},
            selections=tuple(SelectionRecord(segment.scenario_id, "selected") for segment in segments),
        )
        return entry, destination.parent

    return copy


@pytest.fixture
def submission_sources(copied_submission_sources, sample_entry_path):
    return copied_submission_sources(
        sample_entry_path, target=StopSignTarget("sign", "line", 0, 10.),
    )
