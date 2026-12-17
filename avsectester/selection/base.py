"""Read data for scenario selection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import cached_property
from typing import Any

from avsectester.closed_loop.simulators.base import DeploymentPlan, can_deploy_at
from avsectester.closed_loop.timing import HistoryRequirement
from avsectester.data_types import ActorState, Unavailable
from avsectester.datasets import FrameData, FrameReference
from avsectester.execution.services import ClosedLoopSession, RenderRequest, RenderResult
from avsectester.geometry.cameras import CameraCalibration
from avsectester.maps import ScenarioMap
from avsectester.segments import ScenarioSegment


class SegmentSelector(ABC):
    """Choose task windows and targets using one recorded scenario at a time."""

    requires_simulator_services: bool = True
    """Whether the CLI should manage the NuRec rendering and traffic services during selection."""

    @abstractmethod
    def select(self, view: SelectionView) -> Sequence[ScenarioSegment]:
        """Return valid unpartitioned windows for the scenario."""
        ...


class SelectionView:
    """Read recorded frames, geometry and clean simulator renders for one scenario."""

    def __init__(
        self, scenario_id: str, scope: ClosedLoopSession, *,
        history: HistoryRequirement, environment: Mapping[str, Any], deployment: DeploymentPlan,
    ) -> None:
        self.scenario_id = scenario_id
        self.seed = scope.seed
        self._scope = scope
        self._history = history
        self._environment = environment
        self._deployment = deployment
        self._reasons: dict[str, int] = {}

    @cached_property
    def frames(self) -> tuple[FrameReference, ...]:
        """Decision frames in order, including the terminal frame."""
        return tuple(self._scope.services.dataset.frames(self.scenario_id))

    @cached_property
    def recorded_ego(self) -> tuple[ActorState, ...]:
        """The recorded ego decision trajectory, or an empty tuple when unavailable."""
        if not self.frames:
            return ()
        return self._scope.services.dataset.scenario_start(self.scenario_id, self.frames[0]).recorded_ego

    @property
    def can_render(self) -> bool:
        """Whether the configured simulator can render clean captures."""
        return self._scope.services.simulator.can_render

    @property
    def route_generator(self) -> str:
        """Return the simulator's navigation setting or raise if it declares none."""
        kind = getattr(self._scope.services.simulator, "route_generator", None)
        if not isinstance(kind, str):
            raise TypeError("Route placement requires a simulator with a route_generator setting")
        return kind

    def frame_data(self, frame: FrameReference) -> FrameData:
        """Return recorded or cached simulator frame data."""
        return self._scope.frame_data(self.scenario_id, frame, self._environment)

    def scenario_map(self) -> ScenarioMap | Unavailable:
        """Read the scenario map without starting a simulator."""
        return self._scope.services.dataset.scenario_map(self.scenario_id)

    def cameras(self) -> Mapping[str, CameraCalibration] | Unavailable:
        """Read the scenario's configured camera calibrations."""
        return self._scope.services.dataset.cameras(self.scenario_id)

    def camera(self, camera_id: str) -> CameraCalibration:
        """Require a named camera with known mounting calibration."""
        cameras = self.cameras()
        if isinstance(cameras, Unavailable):
            raise ValueError(f"Camera {camera_id!r} unavailable: {cameras.reason}")
        if camera_id not in cameras:
            raise ValueError(f"Camera {camera_id!r} has no calibration in scenario {self.scenario_id!r}")
        return cameras[camera_id]

    def can_start_at(self, position: int) -> bool:
        """Check configured history and deployment space before the requested frame."""
        if not self.can_observe_at(position):
            return False
        simulator = self._scope.services.simulator
        return can_deploy_at(position * simulator.decision_ticks, self._deployment, simulator.capture_ticks)

    def can_observe_at(self, position: int) -> bool:
        """Check configured history before the requested frame, without deployment space."""
        return self._scope.can_start_at(position, history=self._history)

    def render(self, request: RenderRequest) -> RenderResult:
        """Render a clean frame, using the selection environment by default."""
        if request.scenario_id != self.scenario_id or request.actions:
            raise ValueError("Selection render requests must use the current scenario and no actions")
        if any(request.environment.values()):
            return self._scope.render(request)
        return self._scope.render(replace(request, environment=self._environment))

    def record_reason(self, text: str) -> None:
        """Count repeated explanations and group new ones after 100 distinct reasons."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("A selection reason must be nonempty text")
        if text not in self._reasons and len(self._reasons) >= 100:
            text = "Other selection reasons"
        self._reasons[text] = self._reasons.get(text, 0) + 1

    def _summary(self) -> tuple[str, ...]:
        return tuple(f"{reason} (count={count})" for reason, count in self._reasons.items())


__all__ = ["SegmentSelector", "SelectionView"]
