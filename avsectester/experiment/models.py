"""Preparation inputs, their validation, prepared segments and per-treatment results.

These models describe experiments without owning live run resources.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TYPE_CHECKING

from avsectester.validation import require_nonnegative_integer
from avsectester.attacks import OfflineReport
from avsectester.segments import Part, ScenarioSegment, SelectionRecord, encode_segment
from avsectester.closed_loop.environment import merge_environments, normalize_environment
from avsectester.data_types import Unavailable
from avsectester.maps import ScenarioMap
from avsectester.runlog import RunLog
from avsectester.closed_loop.simulators.base import DeploymentPlan, Initialization

if TYPE_CHECKING:
    from .config import ExperimentConfiguration


def _environment_record(environment: Mapping[str, Any]) -> dict[str, Any]:
    """Canonical data for one environment, independent of omitted optional entry keys."""
    from .configuration_summary import summary_value

    normalized = normalize_environment(environment)
    sensors = []
    for entry in normalized["sensors"]:
        record = {"type": entry["type"], "options": dict(entry["options"])}
        if entry.get("camera") is not None:
            record["camera"] = entry["camera"]
        sensors.append(record)
    return summary_value({"world": normalized["world"], "sensors": sensors})


def preparation_record(configuration: ExperimentConfiguration) -> dict[str, Any]:
    """The preparation inputs that saved artifacts depend on, as canonical data.

    Environment values must be data (as accepted by configuration summaries). Anything else
    fails here, before offline work starts.
    """
    return {
        "seed": configuration.runs.seeds[0],
        "timing": asdict(configuration.runs.timing),
        "history": asdict(configuration.avstack.history),
        "offline_environments": {
            name: _environment_record(merge_environments(configuration.runs.environment,
                                                         attack.environment))
            for name, attack in configuration.attacks.items()
        },
    }


def validated_preparation(preparation: Any, attack_names: Any) -> Mapping[str, Any]:
    """Check a preparation record: the first seed and each attack's offline environment."""
    import json

    required = {"seed", "offline_environments", "timing", "history"}
    if not isinstance(preparation, Mapping) or preparation.keys() != required:
        raise ValueError("A preparation record needs seed, offline environments, timing and history")
    require_nonnegative_integer(preparation["seed"], "preparation seed")
    environments = preparation["offline_environments"]
    if not isinstance(environments, Mapping) or set(environments) != set(attack_names):
        raise ValueError("A preparation record needs one offline environment for every attack")
    for name, environment in environments.items():
        if not isinstance(environment, Mapping) or set(environment) != {"world", "sensors"}:
            raise ValueError(f"Offline environment for {name!r} must contain world and sensors")
    try:
        json.dumps(dict(preparation), allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"A preparation record must contain only JSON data: {error}") from None
    return preparation


@dataclass(frozen=True)
class PreparedExperiment:
    """Configured factories, shared segments and artifacts, never a live simulator or session.

    The configuration describes how to create resources. Preparation services are closed before
    this object is returned. Frame caches belong to preparation, not the dataset.
    Saving does not pickle the configuration
    or its factories: loading takes an explicit configuration again.
    """

    configuration: ExperimentConfiguration
    segments: tuple[ScenarioSegment, ...]
    artifacts: Mapping[str, Any]
    selections: tuple[SelectionRecord, ...] = ()
    preparation: Mapping[str, Any] = field(kw_only=True)
    deployment: DeploymentPlan | None = field(default=None, kw_only=True)
    offline_reports: Mapping[str, OfflineReport] = field(default_factory=dict, kw_only=True)
    segments_source: Mapping[str, str] | None = field(default=None, kw_only=True)
    artifact_sources: Mapping[str, Mapping[str, str]] = field(default_factory=dict, kw_only=True)
    initializations: Mapping[str, Mapping[str, Initialization | Unavailable]] = field(default_factory=dict, kw_only=True)

    def __post_init__(self) -> None:
        validated_preparation(self.preparation, self.configuration.attacks)
        expected = self.configuration.scenario_segments
        if self.segments is not expected and [encode_segment(segment) for segment in self.segments] != [
            encode_segment(segment) for segment in expected
        ]:
            raise ValueError("Prepared segments differ from the configured segments")

    def save(self, directory: str | Path) -> Path:
        """Save preparation segments, artifacts and offline reports to an output directory."""
        from .output_directory import save_prepared

        return save_prepared(self, directory)

    @classmethod
    def load(
        cls, config: ExperimentConfiguration | Mapping[str, Any] | str | Path,
        directory: str | Path,
    ) -> PreparedExperiment:
        """Load compatible segments and artifacts without running the offline phase again."""
        from .config import load_configuration
        from .engine import _validate_configuration, _validate_dataset
        from .output_directory import load_prepared

        configuration = load_configuration(config)
        _validate_configuration(configuration)
        prepared = load_prepared(configuration, directory)
        _validate_dataset(configuration)
        return prepared


@dataclass(frozen=True)
class TreatmentResult:
    """The recorded outcome of a named treatment for one segment, seed and repeat."""

    attack_name: str | None
    segment_index: int
    segment: ScenarioSegment
    treatment: str
    seed: int
    log: RunLog
    error: str | None = None
    repeat: int = 0

    @property
    def part(self) -> Part | None:
        """The part assigned to the segment during selection."""
        return self.segment.part

    @property
    def group(self) -> tuple[int, int, int]:
        """Comparison-group key containing the segment index, seed and repeat index."""
        return self.segment_index, self.seed, self.repeat


@dataclass(frozen=True)
class ExperimentResult:
    """Treatment runs, selection outcomes and saved maps for scenarios with selected segments.

    ``scenario_maps`` retains both semantic maps and explicit unavailable reasons. Loading and
    evaluation use this snapshot rather than accessing dataset map services.
    """

    runs: tuple[TreatmentResult, ...] = ()
    selections: tuple[SelectionRecord, ...] = ()
    notices: tuple[str, ...] = ()
    scenario_maps: Mapping[str, ScenarioMap | Unavailable] = field(default_factory=dict)

    @property
    def groups(self) -> dict[tuple[int, int, int], dict[str, RunLog]]:
        """Group treatment results by segment index, seed and repeat index."""
        result: dict[tuple[int, int, int], dict[str, RunLog]] = {}
        for run in self.runs:
            result.setdefault(run.group, {})[run.treatment] = run.log
        return result

    @property
    def failures(self) -> tuple[TreatmentResult, ...]:
        """Failed or incomplete treatment runs."""
        return tuple(run for run in self.runs if run.log.status != "completed")

    @classmethod
    def load(cls, output: str | Path, configuration: ExperimentConfiguration) -> ExperimentResult:
        """Read results without loading artifacts, driving models or simulator runtimes.

        The preparation and configuration define the expected comparison groups. Missing
        run manifests become in-memory incomplete outcomes, so an interrupted/strict execution
        can still be evaluated without being mistaken for a fully completed experiment.
        Existing manifests must agree with both their directory and the prepared segment.
        """
        from .output_directory import load_result

        return load_result(output, configuration)


__all__ = [
    'PreparedExperiment',
    'TreatmentResult',
    'ExperimentResult',
]
