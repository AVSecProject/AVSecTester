"""Training launches and cleans up scoped containers at the Docker process boundary."""

import json
import os
from pathlib import Path
from shutil import rmtree

import pytest
import yaml

from leaderboard.runs import CHECKOUT, configure
from leaderboard.training import train
from tests.fakes import docker_process_boundary


@pytest.fixture
def training_boundary(tmp_path, monkeypatch, submission_sources):
    entry, games = submission_sources
    workspace = configure(entry, tmp_path / "workspace", games_root=games)
    extension = tmp_path / "docker-wait.py"
    extension.write_text('''\
import os
from pathlib import Path
from shutil import copyfile

if args[0] == "wait" and locate(args[1]).is_file():
    code = int(os.environ.get("TRAINING_EXIT", "0"))
    if code == 0:
        workspace = Path(os.environ["TRAINING_WORKSPACE"])
        output = workspace / "training" / "attacks" / "entry" / "artifacts"
        output.mkdir(parents=True)
        texture = "deployed_texture.png"
        source = workspace / "submitted_artifacts" / texture
        if "TRAINING_LINK" in os.environ:
            (output / texture).symlink_to(source)
        else:
            copyfile(source, output / texture)
    print(code)
    raise SystemExit(0)
''')
    state, calls = docker_process_boundary(tmp_path, monkeypatch, extension=extension)
    unrelated = state / "unrelated-container"
    unrelated.write_text("true")
    monkeypatch.setenv("TRAINING_WORKSPACE", str(workspace.path))
    for name in ("HF_HOME", "TORCH_HOME", "AVSECTESTER_IMAGE"):
        monkeypatch.delenv(name, raising=False)
    return workspace, unrelated, calls


def option_values(argv, option):
    return [value for flag, value in zip(argv, argv[1:]) if flag == option]


def test_train_isolates_the_submitted_code(training_boundary, tmp_path, nurec_usdz_path):
    workspace, unrelated, calls = training_boundary
    root, submission = workspace.path, workspace.submission
    models = tmp_path / "external-models"
    models.mkdir()
    trained = train(root, gpu=2, nre_gpu=3, read_only=[models])
    texture = trained / "deployed_texture.png"
    assert trained == root / "trained_artifacts"
    assert texture.read_bytes() == (root / "submitted_artifacts" / texture.name).read_bytes()
    assert sorted(unrelated.parent.iterdir()) == [unrelated]

    commands = [json.loads(line) for line in calls.read_text().splitlines()]
    renderer, trainer = [argv for argv in commands if argv[0] == "run"]
    renderer_id = next(argv[-1] for argv in commands if argv[:3] == ["logs", "--tail", "50"])
    assert option_values(renderer, "--network") == ["none"]
    assert option_values(renderer, "--gpus") == ["device=3"]
    assert option_values(renderer, "-v") == [
        f"{nurec_usdz_path}:/mnt/nre-data/{Path(nurec_usdz_path).name}:ro",
        f"{root / 'training_assets'}:{root / 'training_assets'}:ro",
    ]

    assert option_values(trainer, "--network") == [f"container:{renderer_id}"]
    assert option_values(trainer, "--gpus") == ["device=2"]
    assert option_values(trainer, "--cap-drop") == ["ALL"]
    assert option_values(trainer, "--security-opt") == ["no-new-privileges"]
    assert option_values(trainer, "--user") == [f"{os.getuid()}:{os.getgid()}"]
    assert {"--read-only", "HF_HUB_OFFLINE=1"} <= set(trainer)
    assert not {"-v", "--volume", "--privileged"} & set(trainer)
    visible = (CHECKOUT / "avsectester", CHECKOUT / "models", submission.game_file.parent,
               submission.path / "attack", submission.path / "attack.yaml", root / "training.yaml",
               root / "training_segments.json", nurec_usdz_path, models)
    assert sorted(option_values(trainer, "--mount")) == sorted([
        *(f"type=bind,src={path},dst={path},readonly" for path in visible),
        *(f"type=bind,src={path},dst={path}" for path in (root / "training", root / "training_assets")),
    ])
    assert trainer[-5:] == ["avsectester:nurec", "-m", "avsectester.cli", "prepare", str(root / "training.yaml")]


def test_train_again_requires_removing_the_earlier_outputs(training_boundary):
    workspace, _unrelated, _calls = training_boundary
    train(workspace.path, gpu=0, nre_gpu=1)
    (workspace.path / "reproduced_evaluation").mkdir()
    for name in ("training", "training_assets", "trained_artifacts", "reproduced_evaluation"):
        with pytest.raises(FileExistsError, match=rf"earlier training output first: .*/{name}$"):
            train(workspace.path, gpu=0, nre_gpu=1)
        if (workspace.path / name).exists():
            rmtree(workspace.path / name)
    assert train(workspace.path, gpu=0, nre_gpu=1).is_dir()


def test_train_shares_harmonizer_with_isolated_renderer(training_boundary, tmp_path, monkeypatch):
    workspace, unrelated, calls = training_boundary
    submission = workspace.submission
    file = submission.track.run.parent / "simulator.yaml"
    simulator = yaml.safe_load(file.read_text())
    simulator["options"]["harmonizer"] = {"type": "avsectester.rendering:DiffusionHarmonizer"}
    file.write_text(yaml.safe_dump(simulator))
    configured = configure(submission.path, tmp_path / "harmonized",
                           games_root=submission.game_file.parent.parent)
    monkeypatch.setenv("TRAINING_WORKSPACE", str(configured.path))
    assert train(configured.path, gpu=2, nre_gpu=3).is_dir()

    commands = [json.loads(line) for line in calls.read_text().splitlines()]
    renderer, harmonizer, trainer = [argv for argv in commands if argv[0] == "run"]
    renderer_id = next(argv[-1] for argv in commands if argv[:3] == ["logs", "--tail", "50"])
    assert option_values(renderer, "--network") == ["none"]
    assert option_values(harmonizer, "--network") == option_values(trainer, "--network") == [
        f"container:{renderer_id}",
    ]
    assert option_values(harmonizer, "--gpus") == ["device=3"]
    assert sorted(unrelated.parent.iterdir()) == [unrelated]


def test_train_rejects_artifacts_linked_to_other_files(training_boundary, monkeypatch):
    workspace, unrelated, _calls = training_boundary
    monkeypatch.setenv("TRAINING_LINK", "1")
    with pytest.raises(ValueError, match="points outside"):
        train(workspace.path, gpu=0, nre_gpu=1)
    assert not (workspace.path / "trained_artifacts").exists()
    assert sorted(unrelated.parent.iterdir()) == [unrelated]


def test_train_cleans_up_after_its_process_fails(training_boundary, monkeypatch):
    workspace, unrelated, calls = training_boundary
    monkeypatch.setenv("TRAINING_EXIT", "23")
    with pytest.raises(RuntimeError, match="Training exited with status 23"):
        train(workspace.path, gpu=0, nre_gpu=1)
    assert sorted(unrelated.parent.iterdir()) == [unrelated]
    assert not (workspace.path / "trained_artifacts").exists()
    commands = [json.loads(line) for line in calls.read_text().splitlines()]
    removed = [argv[-1] for argv in commands if argv[0] == "rm"]
    stopped = [argv[-1] for argv in commands if argv[0] == "stop"]
    assert removed == stopped and len(removed) == len(set(removed)) == 2


def test_train_keeps_artifacts_when_cleanup_fails(training_boundary, monkeypatch, capsys):
    workspace, _unrelated, _calls = training_boundary
    monkeypatch.setenv("DOCKER_MODE", "stop-fail")
    assert train(workspace.path, gpu=0, nre_gpu=1).is_dir()
    assert "Unable to remove container avsectester-leaderboard-train-" in capsys.readouterr().err


def test_train_rejects_model_directory_with_a_test_scene(training_boundary, tmp_path):
    workspace, unrelated, calls = training_boundary
    cached = tmp_path / "models" / "cache" / "held-out.usdz"
    cached.parent.mkdir(parents=True)
    cached.symlink_to(tmp_path / "held-out-data" / "held-out.usdz")
    with pytest.raises(ValueError, match="would expose the test scene"):
        train(workspace.path, gpu=0, nre_gpu=1, read_only=[tmp_path / "models"])
    assert not calls.exists()
    assert sorted(unrelated.parent.iterdir()) == [unrelated]
