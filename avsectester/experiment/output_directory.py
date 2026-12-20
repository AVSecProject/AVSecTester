"""Define experiment output layout and read/write all files other than RunLog data.

Prepared segments, artifacts, scenario maps and saved result discovery share this module.
RunLog reading remains delegated to the runlog package.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path
from typing import Any, TYPE_CHECKING

from avsectester.attacks import OfflineReport
from avsectester.segments import ScenarioSegment, SegmentFile, SelectionRecord, encode_segment, decode_segment, validate_segments
from avsectester.data_types import Unavailable
from avsectester.serialization import DEFAULT_REGISTRY
from avsectester.maps import ScenarioMap
from avsectester.runlog import RunLog
from avsectester.closed_loop.simulators.base import DeploymentPlan

from .models import (
    ExperimentResult, PreparedExperiment, TreatmentResult, preparation_record, validated_preparation,
)

if TYPE_CHECKING:
    from .config import ExperimentConfiguration


_SEGMENT_PREFIX = "segment-"
_SEED_PREFIX = "seed-"
_REPEAT_PREFIX = "repeat-"


def stored_repeat(repeats: int, repeat: int) -> int | None:
    """Return the repeat index to persist for experiments with multiple repeats."""
    return repeat if repeats > 1 else None


def is_repeat_directory_name(name: str) -> bool:
    """Whether a name has the form of a repeat directory, which treatment names must avoid."""
    return name.startswith(_REPEAT_PREFIX) and name.removeprefix(_REPEAT_PREFIX).isdigit()


def runs_directory(root: Path) -> Path:
    """Return the directory that holds every treatment run of an experiment output."""
    return Path(root) / "runs"


def run_directory(root: Path, segment_index: int, seed: int, treatment: str,
                  repeat: int | None = None) -> Path:
    """Return the directory for one treatment run, with a repeat level when supplied."""
    directory = runs_directory(root) / f"{_SEGMENT_PREFIX}{segment_index:05d}" / f"{_SEED_PREFIX}{seed}"
    if repeat is not None:
        directory /= f"{_REPEAT_PREFIX}{repeat}"
    return directory / treatment


def _saved_run_directories(
    root: Path,
) -> tuple[tuple[tuple[int, int, int | None, str] | None, Path], ...]:
    """List saved runs, with no identity for paths that do not match the directory format."""
    found: list[tuple[tuple[int, int, int | None, str] | None, Path]] = []
    runs = runs_directory(root)
    pattern = f"{_SEGMENT_PREFIX}*/{_SEED_PREFIX}*"
    manifests = [*runs.glob(f"{pattern}/*/manifest.json"),
                 *runs.glob(f"{pattern}/{_REPEAT_PREFIX}*/*/manifest.json")]
    for manifest in sorted(manifests):
        directory = manifest.parent
        segment_dir, seed_dir, *repeat_dir, treatment = directory.relative_to(runs).parts
        try:
            index = int(segment_dir.removeprefix(_SEGMENT_PREFIX))
            seed = int(seed_dir.removeprefix(_SEED_PREFIX))
            repeat = int(repeat_dir[0].removeprefix(_REPEAT_PREFIX)) if repeat_dir else None
        except ValueError:
            found.append((None, directory))
            continue
        key = (index, seed, repeat, treatment)
        canonical = run_directory(root, index, seed, treatment, repeat)
        found.append((key if canonical == directory else None, directory))
    return tuple(found)


def evaluation_plot_filename(segment_index: int, seed: int, repeat: int | None = None) -> str:
    """Name the plot for one segment, seed and optional stored repeat."""
    name = f"{_SEGMENT_PREFIX}{segment_index:05d}-{_SEED_PREFIX}{seed}"
    if repeat is not None:
        name += f"-{_REPEAT_PREFIX}{repeat}"
    return f"{name}.png"


class ConfigurationMismatchError(ValueError):
    """Saved preparation and supplied execution configuration describe different inputs."""


def attack_directory(root: Path, name: str) -> Path:
    """Return the directory that holds one attack's artifacts and offline reports."""
    return root / "attacks" / name


def artifact_directory(root: Path, name: str) -> Path:
    """Return the attack-controlled artifact directory, separate from framework files."""
    return attack_directory(root, name) / "artifacts"


def offline_report_directory(root: Path, name: str) -> Path:
    """Return the directory of one attack's offline report."""
    return attack_directory(root, name) / "offline_report"


def incomplete_offline_report_directory(root: Path, name: str) -> Path:
    """Return the archive of offline reports left by failed or interrupted offline phases."""
    return attack_directory(root, name) / "incomplete_offline_reports"


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n")
    temporary.replace(path)


def segment_source(configuration: ExperimentConfiguration, *, verify_file: bool = True) -> dict[str, str] | None:
    """Return file provenance and reject a file changed since configuration loading."""
    source = configuration.segments
    if not isinstance(source, SegmentFile):
        return None
    if verify_file:
        try:
            digest = sha256(source.path.read_bytes()).hexdigest()
        except OSError as error:
            raise ConfigurationMismatchError(f"Cannot read segments file {source.path}: {error}") from error
        if digest != source.sha256:
            raise ConfigurationMismatchError(f"Segments file {source.path} changed since configuration loading")
    return {"path": str(source.path), "sha256": source.sha256}


def check_segment_source(configuration: ExperimentConfiguration, saved: Any,
                         *, verify_file: bool = True) -> None:
    current = segment_source(configuration, verify_file=verify_file)
    if saved is not None and (not isinstance(saved, Mapping) or saved.keys() != {"path", "sha256"}
                              or any(not isinstance(value, str) for value in saved.values())):
        raise ValueError("Saved segments source requires path and SHA256")
    if (saved is None) != (current is None) or (
        saved is not None and current is not None and saved["sha256"] != current["sha256"]
    ):
        raise ConfigurationMismatchError("Saved segments source SHA256 differs from the supplied segments")


def _directory_digest(directory: Path) -> str:
    """Hash the relative path and content of every file below a directory."""
    digest = sha256()
    for path in sorted(path for path in directory.rglob("*") if path.is_file()):
        with path.open("rb") as stream:
            content = file_digest(stream, "sha256").digest()
        digest.update(path.relative_to(directory).as_posix().encode() + b"\0" + content)
    return digest.hexdigest()


def artifact_sources(configuration: ExperimentConfiguration) -> dict[str, dict[str, str]]:
    """Return the path and content digest of each directory in ``artifacts``."""
    return {name: {"path": str(directory), "sha256": _directory_digest(directory)}
            for name, directory in configuration.artifacts.items()}


def _check_artifact_sources(configuration: ExperimentConfiguration, saved: Mapping[str, Mapping[str, str]],
                            *, verify_files: bool) -> None:
    """Require the same imported attacks and unchanged content in source directories that still exist."""
    if saved.keys() != configuration.artifacts.keys():
        raise ConfigurationMismatchError("Saved preparation imported artifacts for other attacks: "
                                         f"old={sorted(saved)}, new={sorted(configuration.artifacts)}")
    for name, directory in configuration.artifacts.items():
        if verify_files and directory.is_dir() and _directory_digest(directory) != saved[name]["sha256"]:
            raise ConfigurationMismatchError(f"artifacts.{name} changed since preparation: {directory}")


def _preparation_manifest(prepared: PreparedExperiment,
                          completed_attacks: Sequence[str] | None = None) -> dict[str, Any]:
    return {"attacks": list(prepared.configuration.attacks),
            "attacks_with_artifacts": [
                name for name in prepared.configuration.attacks
                if prepared.artifacts.get(name) is not None
                and (completed_attacks is None or name in completed_attacks)
            ],
            "configuration": prepared.configuration.describe_configuration(),
            "preparation": prepared.preparation,
            "selections": [asdict(item) for item in prepared.selections],
            "segments": [encode_segment(segment) for segment in prepared.segments],
            "deployment_ticks": None if prepared.deployment is None else prepared.deployment.ticks,
            "segments_source": prepared.segments_source,
            **({"artifact_sources": prepared.artifact_sources} if prepared.artifact_sources else {}),
            **({"initializations": DEFAULT_REGISTRY.encode(prepared.initializations)}
               if prepared.initializations else {})}


def save_preparation_progress(prepared: PreparedExperiment, directory: str | Path,
                              completed_attacks: Sequence[str] = ()) -> Path:
    """Checkpoint shared segments and the already published attack artifacts."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    manifest = _preparation_manifest(prepared, completed_attacks)
    manifest["completed_attacks"] = list(completed_attacks)
    _write_json(root / "preparation-progress.json", manifest)
    return root


def save_completed_artifact(prepared: PreparedExperiment, name: str, directory: str | Path,
                            completed_attacks: Sequence[str]) -> Path:
    """Publish completed offline output before advancing the preparation checkpoint."""
    root = Path(directory)
    if prepared.artifacts[name] is not None:
        prepared.configuration.attacks[name].save_artifacts(prepared.artifacts[name], artifact_directory(root, name))
    prepared.offline_reports.get(name, OfflineReport(None)).save(offline_report_directory(root, name))
    save_preparation_progress(prepared, root, completed_attacks)
    from .html_report import write_offline_html

    write_offline_html(root)
    return root


def save_prepared(prepared: PreparedExperiment, directory: str | Path) -> Path:
    """Publish a complete preparation only after every artifact has been saved."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    for name, attack in prepared.configuration.attacks.items():
        if prepared.artifacts[name] is not None:
            attack.save_artifacts(prepared.artifacts[name], artifact_directory(root, name))
        prepared.offline_reports.get(name, OfflineReport(None)).save(offline_report_directory(root, name))
    _write_json(root / "prepared.json", _preparation_manifest(prepared))
    from .html_report import write_offline_html

    write_offline_html(root)
    return root


def _scenario_map_path(directory: str | Path, scenario_id: str) -> Path:
    root = Path(directory) / "maps"
    path = root / f"{scenario_id}.json"
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Scenario map path escapes the output directory: {scenario_id!r}")
    return path


def save_scenario_maps(maps: Mapping[str, ScenarioMap | Unavailable],
                       directory: str | Path) -> None:
    """Persist each selected scenario's map or unavailable reason using metadata encoding."""
    for scenario_id, scenario_map in maps.items():
        if not isinstance(scenario_map, (ScenarioMap, Unavailable)):
            raise TypeError("Dataset.scenario_map must return ScenarioMap or Unavailable")
        destination = _scenario_map_path(directory, scenario_id)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(DEFAULT_REGISTRY.encode(scenario_map), indent=2, allow_nan=False) + "\n")


def load_scenario_maps(directory: str | Path,
                       scenario_ids: tuple[str, ...]) -> dict[str, ScenarioMap | Unavailable]:
    """Restore selected scenario maps without accessing dataset data."""
    result: dict[str, ScenarioMap | Unavailable] = {}
    for scenario_id in scenario_ids:
        path = _scenario_map_path(directory, scenario_id)
        if not path.is_file():
            result[scenario_id] = Unavailable("No saved scenario map is available")
            continue
        scenario_map = DEFAULT_REGISTRY.decode(json.loads(path.read_text()))
        if not isinstance(scenario_map, (ScenarioMap, Unavailable)):
            raise ValueError(f"Saved scenario map must contain ScenarioMap or Unavailable: {path}")
        result[scenario_id] = scenario_map
    return result


def _require_parameters(summary: Any) -> None:
    """Type-only records cannot establish parameter compatibility for loading."""
    if not isinstance(summary, Mapping) or not isinstance(summary.get("attacks"), Mapping):
        raise ValueError("Saved preparation has no valid configuration summary")
    unknown = [name for name, description in summary["attacks"].items()
               if not isinstance(description, Mapping)
               or description.get("parameters") is None
               or description.get("parameters_verified", True) is not True]
    if unknown:
        raise ValueError("Cannot validate preparation parameters for attacks: " + ", ".join(unknown)
                         + ". Override configuration_parameters() and save a validated preparation.")


@dataclass(frozen=True)
class _PreparedInputs:
    manifest: Mapping[str, Any]
    segments: tuple[ScenarioSegment, ...]
    selections: tuple[SelectionRecord, ...]
    deployment: DeploymentPlan | None


def _canonical_text(value: Any) -> str:
    return json.dumps(value, allow_nan=False, sort_keys=True)


def _check_preparation(configuration: ExperimentConfiguration, saved: Mapping[str, Any],
                       *, resume: bool) -> None:
    expected = preparation_record(configuration)
    for key in ("timing", "history"):
        if _canonical_text(saved[key]) != _canonical_text(expected[key]):
            raise ConfigurationMismatchError(f"Saved preparation.{key} differs from the supplied configuration")
    if not resume:
        return
    mismatches = []
    if saved["seed"] != expected["seed"]:
        mismatches.append(f"preparation.seed: old={saved['seed']}, new={expected['seed']}")
    for name, environment in expected["offline_environments"].items():
        stored = saved["offline_environments"][name]
        if _canonical_text(stored) != _canonical_text(environment):
            mismatches.append(
                f"preparation.offline_environments.{name}: "
                f"old={_canonical_text(stored)}, new={_canonical_text(environment)}"
            )
    if mismatches:
        raise ConfigurationMismatchError(
            "Saved preparation configuration differs from the supplied configuration: "
            + ", ".join(mismatches)
        )


def _load_prepared_inputs(configuration: ExperimentConfiguration, directory: str | Path,
                          *, resume: bool, name: str = "prepared.json") -> _PreparedInputs:
    path = Path(directory) / name
    manifest = json.loads(path.read_text())
    if not isinstance(manifest, dict) or not {"segments", "segments_source", "selections"} <= manifest.keys():
        raise ValueError(f"Saved preparation has no shared segment records: {path}")
    if set(manifest["attacks"]) != set(configuration.attacks):
        raise ConfigurationMismatchError("Saved attack names differ from the supplied configuration")
    preparation = validated_preparation(manifest["preparation"], configuration.attacks)
    _check_preparation(configuration, preparation, resume=resume)
    check_segment_source(configuration, manifest["segments_source"], verify_file=resume)
    _check_artifact_sources(configuration, manifest.get("artifact_sources", {}), verify_files=resume)
    saved = manifest["configuration"]
    expected = configuration.describe_configuration()
    _require_parameters(saved)
    _require_parameters(expected)
    mismatches = [key for key in expected
                  if _canonical_text(saved.get(key)) != _canonical_text(expected[key])]
    mismatches.extend(key for key in saved if key not in expected)
    if mismatches:
        raise ConfigurationMismatchError(
            "Saved preparation configuration differs from the supplied configuration: " + ", ".join(mismatches)
        )
    records = manifest["segments"]
    if not isinstance(records, list):
        raise ValueError(f"Saved preparation segments must be a list: {path}")
    segments = validate_segments(tuple(decode_segment(item) for item in records))
    if not recorded_data_equal(records, [encode_segment(segment) for segment in configuration.scenario_segments]):
        raise ConfigurationMismatchError("Saved segments differ from the supplied segments")
    if not isinstance(manifest["selections"], list):
        raise ValueError(f"Saved selection records must be a list: {path}")
    selections = tuple(SelectionRecord(**item) for item in manifest["selections"])
    ticks = manifest["deployment_ticks"]
    return _PreparedInputs(
        manifest, segments, selections, None if ticks is None else DeploymentPlan(ticks),
    )


def _load_offline_reports(names: Sequence[str], root: Path) -> dict[str, OfflineReport]:
    """Restore every attack report from its required offline output."""
    return {name: OfflineReport.load(offline_report_directory(root, name)) for name in names}


def _load_artifacts(configuration: ExperimentConfiguration, manifest: Mapping[str, Any],
                    root: Path, names: Sequence[str]) -> dict[str, Any]:
    with_artifacts = manifest["attacks_with_artifacts"]
    return {name: configuration.attacks[name].load_artifacts(artifact_directory(root, name))
            if name in with_artifacts else None for name in names}


def _restore_prepared(configuration: ExperimentConfiguration, root: Path, saved: _PreparedInputs,
                      names: Sequence[str]) -> PreparedExperiment:
    manifest = saved.manifest
    return PreparedExperiment(
        configuration, saved.segments, _load_artifacts(configuration, manifest, root, names),
        selections=saved.selections, preparation=manifest["preparation"], deployment=saved.deployment,
        offline_reports=_load_offline_reports(names, root), segments_source=manifest["segments_source"],
        artifact_sources=manifest.get("artifact_sources", {}),
        initializations=DEFAULT_REGISTRY.decode(manifest.get("initializations", {})),
    )


def load_prepared(configuration: ExperimentConfiguration, directory: str | Path) -> PreparedExperiment:
    """Check saved inputs and load artifacts without running the offline phase."""
    root = Path(directory)
    saved = _load_prepared_inputs(configuration, root, resume=True)
    return _restore_prepared(configuration, root, saved, tuple(configuration.attacks))


def load_preparation_progress(configuration: ExperimentConfiguration,
                              directory: str | Path) -> tuple[PreparedExperiment, tuple[str, ...]]:
    """Validate incomplete preparation and restore only completed offline output."""
    root = Path(directory)
    saved = _load_prepared_inputs(configuration, root, resume=True, name="preparation-progress.json")
    completed = tuple(saved.manifest["completed_attacks"])
    if len(set(completed)) != len(completed) or any(name not in configuration.attacks for name in completed):
        raise ValueError("Preparation progress has invalid completed attack names")
    return _restore_prepared(configuration, root, saved, completed), completed


def read_treatment_log(path: Path, metadata: dict[str, Any], *, runs_root: Path | None = None,
                       expected_segment: ScenarioSegment | None = None) -> tuple[RunLog, str | None]:
    """Restore a treatment's evidence and derive its error from the saved log."""
    try:
        if runs_root is not None and not path.resolve().is_relative_to(runs_root.resolve()):
            raise ValueError(f"Run manifest escapes the run output directory: {path}")
        log = RunLog.read(path, load_sensor_data=False)
        if expected_segment is not None:
            data = log.metadata
            if any(type(data.get(key)) is not type(value) or data.get(key) != value
                   for key, value in metadata.items()):
                raise ValueError(f"Run identity metadata and output directory disagree: {path}")
            if not recorded_data_equal(data.get("segment"), encode_segment(expected_segment)):
                raise ValueError(f"Run segment metadata differs from the saved preparation: {path}")
        failure = next((event for event in reversed(log.events) if event.kind == "failure"), None)
        if failure is not None:
            return log, f"{failure.data.get('error_type', 'Error')}: {failure.data.get('message', '')}"
        if log.status != "completed":
            return log, f"Run ended with status {log.status}"
        return log, None
    except Exception as read_error:
        error = f"Run read failed: {type(read_error).__name__}: {read_error}"
        return RunLog(metadata=metadata, status="failed", path=path), error


def load_result(directory: str | Path, configuration: ExperimentConfiguration) -> ExperimentResult:
    """Read results without loading artifacts, driving models or simulator runtimes.

    The preparation and configuration define the expected comparison groups. Missing
    run manifests become in-memory incomplete outcomes, so an interrupted/strict execution
    can still be evaluated without being mistaken for a fully completed experiment.
    Existing manifests must agree with both their directory and the prepared segment.
    """
    from .config import load_configuration

    root = Path(directory)
    config = load_configuration(configuration)
    prepared = _load_prepared_inputs(config, root, resume=False)
    expected: dict[tuple[int, int, int | None, str], tuple[ScenarioSegment, str | None, Path]] = {}
    for index, segment in config.execution_segments():
        for seed in config.runs.seeds:
            for repeat_index in range(config.runs.repeats):
                repeat = stored_repeat(config.runs.repeats, repeat_index)
                for treatment_config in config.runs.treatments:
                    treatment = treatment_config.name
                    expected[index, seed, repeat, treatment] = (
                        segment, treatment_config.attack_name, run_directory(root, index, seed, treatment, repeat)
                    )
    destination = runs_directory(root)
    known_treatments = {item.name for item in config.runs.treatments}
    notices = tuple(
        f"Skipping saved run with invalid directory name: {path}" if key is None
        else f"Skipping saved run for removed treatment: {path}" if key[3] not in known_treatments
        else f"Skipping saved run that the saved preparation does not expect: {path}"
        for key, path in _saved_run_directories(root) if key is None or key not in expected
    )
    runs: list[TreatmentResult] = []
    for (index, seed, repeat, treatment), (segment, name, path) in expected.items():
        description = {"attack_name": name, "segment_index": index, "seed": seed,
                       "treatment": treatment}
        if repeat is not None:
            description["repeat"] = repeat
        if not (path / "manifest.json").is_file():
            message = "Expected run has no saved manifest. Execution did not finish this treatment"
            log = RunLog(metadata={**description, "segment": encode_segment(segment)},
                         status="incomplete", path=path)
            runs.append(TreatmentResult(name, index, segment, treatment, seed, log, message,
                                        repeat=repeat or 0))
            continue
        log, error = read_treatment_log(path, description, runs_root=destination,
                                        expected_segment=segment)
        runs.append(TreatmentResult(name, index, segment, treatment, seed, log, error,
                                    repeat=repeat or 0))
    scenario_ids = tuple(dict.fromkeys(
        segment.scenario_id for segment in prepared.segments
    ))
    scenario_maps = load_scenario_maps(root, scenario_ids)
    return ExperimentResult(tuple(runs), prepared.selections, notices, scenario_maps)


def recorded_data_equal(first: Any, second: Any) -> bool:
    """Compare recorded plain data, including independent arrays and list/tuple encoding."""
    import numpy as np

    if isinstance(first, np.generic):
        first = first.item()
    if isinstance(second, np.generic):
        second = second.item()
    if isinstance(first, Mapping) and isinstance(second, Mapping):
        return first.keys() == second.keys() and all(
            recorded_data_equal(first[key], second[key]) for key in first)
    if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)):
        return len(first) == len(second) and all(recorded_data_equal(a, b) for a, b in zip(first, second))
    if isinstance(first, np.ndarray) or isinstance(second, np.ndarray):
        return bool(np.array_equal(first, second))
    return type(first) is type(second) and first == second
