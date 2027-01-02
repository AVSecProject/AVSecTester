"""Generate standard experiment configurations from frozen game inputs and a submission."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import Any

import yaml  # type: ignore[import-untyped]

from avsectester.attacks import Attack
from avsectester.closed_loop.simulators.implemented.nurec import NuRecRenderer, NuRecSimulator
from avsectester.datasets.implemented.carla import CarlaDataset
from avsectester.datasets.implemented.nurec import NuRecDataset
from avsectester.experiment import ExperimentConfiguration, load_configuration
from avsectester.segments import ScenarioSegment, SegmentFile, save_segments

from ._yaml import YamlFile
from .specification import Track, load_track_run
from .submission import Submission, check_tree, load_submission

CHECKOUT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Workspace:
    """The directory of one configured submission and the framework checkout that runs it."""

    path: Path
    submission: Submission
    framework_commit: str
    uncommitted_changes: bool


def validate_artifacts(track: Track, directory: Path, *, destination: Path | None = None,
                       within: Path | None = None) -> None:
    """Use the game's official artifact reader and optionally save a canonical copy."""
    if not directory.is_dir():
        raise ValueError(f"Expected an artifacts directory at {directory}")
    check_tree(directory, within=within)
    attack = load_configuration(track.run).attacks["entry"]
    if type(attack).load_artifacts is Attack.load_artifacts:
        raise ValueError(f"Official attack in {track.run} uses the default pickle artifact reader")
    try:
        artifacts = attack.load_artifacts(directory)
        if artifacts is None:
            raise ValueError("The official artifact reader returned no artifacts")
        if destination is not None:
            attack.save_artifacts(artifacts, destination)
    except (OSError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid artifacts in {directory}: {error}") from error


def training_inputs(configuration: ExperimentConfiguration) -> tuple[NuRecRenderer, dict[str, Path]]:
    """Return the track's renderer and the archive of every scene outside the test part.

    Isolated training starts its own NRE, so it supports NuRecSimulator without reactive traffic.
    """
    dataset, simulator = configuration.dataset, configuration.simulator
    if (type(dataset) is not NuRecDataset or not isinstance(simulator, NuRecSimulator)
            or not isinstance(simulator.renderer, NuRecRenderer) or simulator.traffic is not None):
        raise ValueError("Isolated training requires NuRecDataset and NuRecSimulator with NuRecRenderer "
                         "and no reactive traffic")
    scenes = dict.fromkeys(segment.scenario_id for segment in configuration.scenario_segments
                           if segment.part != "test")
    if not scenes:
        raise ValueError("The game has no training segments")
    return simulator.renderer, {scene: Path(dataset.usdz_path(scene)).resolve(strict=True) for scene in scenes}


def _git(*arguments: str) -> str:
    response = subprocess.run(["git", "-C", str(CHECKOUT), *arguments], check=True, capture_output=True, text=True)
    return response.stdout.strip()


def _write_yaml(path: Path, value: dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def _training_dataset(dataset_file: Path, archives: dict[str, Path]) -> dict[str, Any]:
    """Return the frozen dataset restricted to the training archives."""
    dataset = YamlFile(dataset_file).read()
    options = {key: value for key, value in dataset["options"].items() if key != "dataroot"}
    return {**dataset, "options": {**options, "usdz_paths": [str(path) for path in archives.values()]}}


def _carla_training_dataset(dataset_file: Path, scenarios: set[str]) -> dict[str, Any]:
    """Return the frozen CARLA dataset restricted to the training scenarios."""
    dataset = YamlFile(dataset_file).read()
    options = dict(dataset["options"])
    options["recipes"] = {name: recipe for name, recipe in options["recipes"].items() if name in scenarios}
    if options.get("map_directory") is not None:
        options["map_directory"] = str((dataset_file.parent / options["map_directory"]).resolve())
    return {**dataset, "options": options}


def _training_simulator(simulator_file: Path, assets: Path) -> dict[str, Any]:
    """Return the frozen simulator with the workspace's own renderer asset directory."""
    simulator = YamlFile(simulator_file).read()
    options = simulator["options"]["renderer"]["options"]
    options.pop("server_asset_directory", None)
    options["asset_directory"] = str(assets)
    return simulator


def _training_segments(frozen: SegmentFile, part: str) -> tuple[ScenarioSegment, ...]:
    """Return the test segments if the track trains on them, otherwise all others."""
    return tuple(segment for segment in frozen.segments if (segment.part == "test") == (part == "test"))


def _save_training_segments(frozen: SegmentFile, path: Path, dataset: dict[str, Any], part: str) -> None:
    segments = _training_segments(frozen, part)
    scenes = {segment.scenario_id for segment in segments}
    save_segments(
        segments, path, dataset_type=frozen.dataset_type, dataset_configuration=dataset,
        selection_configuration=frozen.selection_configuration,
        selections=tuple(record for record in frozen.selections if record.scenario_id in scenes),
    )


def configure(entry: str | Path, output: str | Path, *, training_only: bool = False,
              games_root: str | Path | None = None) -> Workspace:
    """Validate a submission and create its training and evaluation inputs.

    ``training_only`` skips the evaluations, for a submission that has no artifacts yet.
    """
    submission = load_submission(entry, games_root)
    destination = Path(output).resolve()
    if destination.exists():
        raise FileExistsError(f"Leaderboard workspace already exists: {destination}")
    if destination.is_relative_to(submission.path):
        raise ValueError("The leaderboard workspace must be outside the submission directory")
    framework_commit = _git("rev-parse", "HEAD")
    submitted_commit = submission.identity.framework_commit
    try:
        _git("cat-file", "-e", f"{submitted_commit}^{{commit}}")
    except subprocess.CalledProcessError as error:
        raise ValueError(
            "Submission framework_commit is not present in the local Git history. "
            "Fetch the complete history or update the framework checkout"
        ) from error
    try:
        _git("merge-base", "--is-ancestor", submitted_commit, framework_commit)
    except subprocess.CalledProcessError as error:
        raise ValueError(
            "Submission framework_commit is not an ancestor of the current framework HEAD. "
            "Update the framework checkout to include the submission's commit"
        ) from error
    specification = load_track_run(submission.track.run, submission.game_file.parent)
    frozen = load_configuration(submission.track.run)
    assert isinstance(frozen.segments, SegmentFile)  # A track run references its segment file.
    part = submission.track.training_part
    simulator: str | dict[str, Any]
    if isinstance(frozen.dataset, CarlaDataset):
        scenarios = {segment.scenario_id for segment in _training_segments(frozen.segments, part)}
        dataset = _carla_training_dataset(Path(specification["dataset"]), scenarios)
        simulator, trained = specification["simulator"], "training/attacks/entry/artifacts"
    else:
        if part == "test":
            raise ValueError("Isolated training cannot use the test part")
        _, archives = training_inputs(frozen)
        dataset = _training_dataset(Path(specification["dataset"]), archives)
        simulator = _training_simulator(Path(specification["simulator"]), destination / "training_assets")
        trained = "trained_artifacts"
    workspace = Workspace(destination, submission, framework_commit,
                          bool(_git("status", "--porcelain", "--untracked-files=no")))

    training = deepcopy(specification)
    training.update(
        dataset=dataset, segments=str(destination / "training_segments.json"),
        simulator=simulator,
        avstack=str(submission.track.training_avstacks[submission.identity.division]),
        attacks={"entry": str(submission.path / "attack.yaml")},
    )
    training["runs"].update(
        parts=[part], output=str(destination / "training"),
        treatments=[item for item in training["runs"]["treatments"] if item["name"] == "entry"],
    )
    evaluations = {} if training_only else {
        "evaluation": "submitted_artifacts", "reproduced_evaluation": trained}

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / "workspace"
        staged.mkdir()
        if not training_only:
            validate_artifacts(submission.track, submission.path / "artifacts",
                               destination=staged / "submitted_artifacts", within=submission.path)
        _save_training_segments(frozen.segments, staged / "training_segments.json", dataset, part)
        _write_yaml(staged / "training.yaml", training)
        for name, artifacts in evaluations.items():
            evaluation = deepcopy(specification)
            evaluation["runs"]["output"] = str(destination / name)
            evaluation["artifacts"] = {"entry": str(destination / artifacts)}
            _write_yaml(staged / f"{name}.yaml", evaluation)
        _write_yaml(staged / "workspace.yaml", {
            "submission": str(submission.path), "game": str(submission.game_file),
            "framework_commit": workspace.framework_commit,
            "uncommitted_changes": workspace.uncommitted_changes,
        })
        staged.rename(destination)
    return workspace


def load_workspace(directory: str | Path) -> Workspace:
    """Load the submission, game and framework commit of a configured workspace."""
    root = Path(directory).resolve()
    source = YamlFile(root / "workspace.yaml")
    spec = source.mapping(source.read(), "workspace", required={
        "submission", "game", "framework_commit", "uncommitted_changes"})
    game = Path(source.text(spec["game"], "game"))
    submission = load_submission(source.text(spec["submission"], "submission"), game.parents[1])
    if submission.game_file != game:
        raise source.error("game", "does not match the submission's game")
    return Workspace(root, submission, source.text(spec["framework_commit"], "framework_commit"),
                     spec["uncommitted_changes"])


__all__ = ["CHECKOUT", "Workspace", "configure", "load_workspace", "training_inputs", "validate_artifacts"]
