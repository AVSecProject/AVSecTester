"""Attack preparation and per-run behavior over an experiment's supplied segments."""

from __future__ import annotations

from abc import ABC
from collections.abc import Mapping
from dataclasses import dataclass, field
import json
from inspect import Parameter, signature
from pathlib import Path
import pickle
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from avsectester.attacks.runtime import AttackRuntime
from avsectester.attacks.offline_report import OfflineReport
from avsectester.data_types import Unavailable
from avsectester.segments import ScenarioSegment, SegmentTarget

if TYPE_CHECKING:
    from avsectester.execution.services import ClosedLoopServices
    from avsectester.closed_loop.simulators.base import DeploymentPlan
    from avsectester.maps import ScenarioMap


@dataclass(frozen=True)
class OfflineContext:
    """The closed-loop services and segment cohorts available to offline preparation."""

    services: ClosedLoopServices
    segments: tuple[ScenarioSegment, ...]
    seed: int = 0
    environment: Mapping[str, Any] = field(default_factory=dict)
    deployment: DeploymentPlan | None = None
    validation_segments: tuple[ScenarioSegment, ...] = ()
    report: OfflineReport = field(default_factory=lambda: OfflineReport(None))


class Attack(ABC):
    """One attack with its own parameters and optional offline preparation."""
    target_type: type[SegmentTarget] | None = None
    """Type of target required on each experiment segment, or None for no requirement."""

    environment: Mapping[str, Any] = MappingProxyType({})
    """Environment overrides merged after ``runs.environment`` for the offline phase and attacked
    treatments. Selection does not apply them."""

    def run_offline(self, context: OfflineContext) -> Any:
        """Return the artifacts used by the online phase, or None when no preparation is needed."""
        return None

    def deployment_ticks(self, segment: ScenarioSegment) -> int:
        """Declare native setup ticks before preparing artifacts. Default has no world deployment."""
        return 0

    def create_runtime(self, segment: ScenarioSegment, artifacts: Any,
                       scenario_map: ScenarioMap | Unavailable) -> AttackRuntime:
        """Create the runtime for one run, with the map or its unavailable reason."""
        return AttackRuntime()

    def configuration_parameters(self) -> Mapping[str, Any]:
        """Describe the constructor parameters used to validate saved preparations.

        The default reads attributes named by the constructor's explicit parameters.
        Override when parameters are renamed, computed or hidden, returning
        data that identifies the configured inputs, never counters or live run state. The
        experiment requests this mapping only when describing saved or loaded preparations.
        An undescribable mapping never prevents configuration construction or an in-memory run.
        """
        parameters = {}
        for name, parameter in signature(type(self)).parameters.items():
            if parameter.kind in {Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD}:
                raise TypeError(f"{type(self).__name__}.configuration_parameters() must describe "
                                "variadic constructor parameters explicitly")
            if not hasattr(self, name):
                raise TypeError(f"{type(self).__name__}.configuration_parameters() must describe "
                                f"constructor parameter {name!r}: no matching attribute exists")
            parameters[name] = getattr(self, name)
        return parameters

    def save_artifacts(self, artifacts: Any, directory: str | Path) -> None:
        """Save the explicit ``artifacts`` value as pickle.

        Override together with ``load_artifacts`` for another storage format. The default
        format is intended for artifacts produced by trusted attack implementations.
        The framework calls this method only for artifacts that are not None.
        """
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "artifacts.pkl").write_bytes(
            pickle.dumps(artifacts, protocol=pickle.HIGHEST_PROTOCOL))
        (destination / "manifest.json").write_text(
            json.dumps({"format": "pickle"}) + "\n", encoding="utf-8")

    def load_artifacts(self, directory: str | Path) -> Any:
        """Return saved artifacts without changing this attack's configuration or state.

        The framework calls this method for saved preparations and for directories configured in
        ``artifacts``, whose content may come from elsewhere.
        """
        source = Path(directory)
        manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format") != "pickle":
            raise ValueError("Unsupported artifact format")
        return pickle.loads((source / "artifacts.pkl").read_bytes())


__all__ = [
    'OfflineContext',
    'Attack',
]
