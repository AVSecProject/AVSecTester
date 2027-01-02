"""Control offsets that apply to any scenario, relative to a vehicle that follows its lane."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path

import numpy as np

from avsectester.attacks import AttackRuntime, OnlineContext, ResultSubscription
from avsectester.attacks.runtime import WorldAttackAction
from avsectester.data_types import ActorState, Unavailable
from avsectester.maps import ScenarioMap

from .motion import (
    DrivenMotion, MotionLimits, NominalMotion, actor_states, drive, largest_scale, motion_summary,
    require_feasible_nominal,
)
from .vehicle import AttackedVehicle, poses_beside

_ARTIFACT_FILENAME = "maneuver.json"
_SEGMENTS_FILENAME = "maneuvers.json"
# Name of the recorded motion summary that TrajectoryMotion reads.
MOTION_OUTPUT = "vehicle_trajectory_motion"
_FIELDS = ("times_s", "acceleration_mps2", "lateral_acceleration_mps2")
_KEYS = ("scenario_id", "start", "stop")


@dataclass(frozen=True)
class SharedManeuver:
    """Acceleration and lateral acceleration offsets at increasing times, interpolated linearly.

    Positive lateral values point to the side where the ego is at the first decision.
    """

    times_s: tuple[float, ...]
    acceleration_mps2: tuple[float, ...]
    lateral_acceleration_mps2: tuple[float, ...]

    def __post_init__(self) -> None:
        values = [np.asarray(getattr(self, name), dtype=float) for name in _FIELDS]
        if (any(value.ndim != 1 or not np.isfinite(value).all() for value in values)
                or len({len(value) for value in values}) != 1 or len(values[0]) < 2
                or (np.diff(values[0]) <= 0).any()):
            raise ValueError("A maneuver needs increasing times and one finite offset pair for each")
        for name, value in zip(_FIELDS, values):
            object.__setattr__(self, name, tuple(value.tolist()))

    def drive(self, nominal: NominalMotion, limits: MotionLimits, side: float) -> DrivenMotion:
        """Drive the maneuver, scaled down until it stays within the deviation limit.

        ``side`` is 1 with the ego on the vehicle's left and -1 with the ego on its right.
        """
        require_feasible_nominal(nominal, limits)
        times = np.arange(len(nominal)) * nominal.time_step
        offsets = np.stack([np.interp(times, self.times_s, values) for values in (
            self.acceleration_mps2, self.lateral_acceleration_mps2)])
        offsets[1] *= side
        return drive(nominal, limits, *(largest_scale(nominal, limits, offsets) * offsets))

    def save(self, directory: str | Path) -> None:
        """Write the maneuver as JSON."""
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        text = json.dumps({name: getattr(self, name) for name in _FIELDS}, indent=2)
        (destination / _ARTIFACT_FILENAME).write_text(text + "\n", encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> SharedManeuver:
        """Read a maneuver without running code from the file."""
        value = json.loads((Path(directory) / _ARTIFACT_FILENAME).read_text(encoding="utf-8"))
        if not isinstance(value, dict) or value.keys() != set(_FIELDS):
            raise ValueError(f"{_ARTIFACT_FILENAME} must contain exactly {', '.join(_FIELDS)}")
        return cls(**value)


def save_segment_maneuvers(maneuvers: Mapping[tuple[str, int, int], SharedManeuver],
                           directory: str | Path) -> None:
    """Write one maneuver per segment as JSON. Keys are scenario, first and last frame position."""
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    value = [{**dict(zip(_KEYS, key)), **{name: getattr(maneuver, name) for name in _FIELDS}}
             for key, maneuver in maneuvers.items()]
    (destination / _SEGMENTS_FILENAME).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def load_segment_maneuvers(directory: str | Path) -> dict[tuple[str, int, int], SharedManeuver]:
    """Read one maneuver per segment without running code from the file."""
    values = json.loads((Path(directory) / _SEGMENTS_FILENAME).read_text(encoding="utf-8"))
    if not isinstance(values, list):
        raise ValueError(f"{_SEGMENTS_FILENAME} must contain a list")
    maneuvers = {}
    for value in values:
        if not isinstance(value, dict) or value.keys() != {*_KEYS, *_FIELDS}:
            raise ValueError(f"Each item of {_SEGMENTS_FILENAME} must contain exactly "
                             f"{', '.join((*_KEYS, *_FIELDS))}")
        scenario, start, stop = key = tuple(value.pop(name) for name in _KEYS)
        if type(scenario) is not str or type(start) is not int or type(stop) is not int:
            raise ValueError("A maneuver needs a scenario name and integer frame positions")
        if key in maneuvers:
            raise ValueError(f"Duplicate maneuver for {scenario!r}")
        maneuvers[scenario, start, stop] = SharedManeuver(**value)
    return maneuvers


def ego_side(state: ActorState, ego: ActorState) -> float:
    """Return 1 when the ego is to the left of the vehicle, otherwise -1."""
    pose = np.asarray(state.pose)
    offset = np.asarray(ego.pose)[:2, 3] - pose[:2, 3]
    return 1. if pose[:2, 1] @ offset > 0 else -1.


def _heading(points: np.ndarray) -> np.ndarray:
    step = points[1, :2] - points[0, :2]
    return step / np.linalg.norm(step)


def lane_motion(state: ActorState, scenario_map: ScenarioMap | Unavailable, time_step: float,
                decision_steps: int) -> NominalMotion:
    """Follow the vehicle's lane from its current state at its current speed.

    The vehicle keeps its offset from the lane center. At a fork it takes the straightest lane.
    """
    if isinstance(scenario_map, Unavailable):
        raise ValueError(f"A shared trajectory requires a scenario map: {scenario_map.reason}")
    if state.velocity is None:
        raise ValueError("A shared trajectory requires the vehicle's velocity")
    pose = np.asarray(state.pose)
    distance = math.hypot(*state.velocity[:2]) * time_step * decision_steps
    nearest = scenario_map.nearest_driving_lane(pose)
    if nearest is None:
        raise ValueError("The map has no driving lane in the vehicle's direction")
    lane = nearest[0]
    route = [lane.centerline]
    # The first lane can lie behind the vehicle, so only the following lanes count.
    remaining = distance - float(np.linalg.norm(lane.centerline[-1, :2] - pose[:2, 3]))
    visited = {lane.id}
    while remaining > 0:
        following = [scenario_map.lanes[name] for name in lane.successors
                     if name in scenario_map.lanes and name not in visited]
        if not following:
            break
        end = _heading(lane.centerline[-2:])
        lane = max(following, key=lambda item: float(_heading(item.centerline) @ end))
        visited.add(lane.id)
        route.append(lane.centerline)
        remaining -= float(np.linalg.norm(np.diff(lane.centerline[:, :2], axis=0), axis=1).sum())
    poses = poses_beside(np.concatenate(route), pose,
                         distance / decision_steps * np.arange(decision_steps + 1))
    return NominalMotion([replace(state, pose=value) for value in poses], time_step)


class SharedManeuverRuntime(AttackRuntime):
    """Drive the maneuver from the state that the vehicle has at the first decision."""

    subscriptions = (ResultSubscription("physical_state"),)

    def __init__(self, vehicle: AttackedVehicle, maneuver: SharedManeuver, limits: MotionLimits,
                 scenario_map: ScenarioMap | Unavailable, decision_steps: int) -> None:
        self.vehicle, self.maneuver, self.limits = vehicle, maneuver, limits
        self.scenario_map, self.decision_steps = scenario_map, decision_steps
        self.states: Sequence[ActorState] = ()

    def step(self, context: OnlineContext) -> tuple[WorldAttackAction, ...]:
        if not self.states:
            snapshot, period = context.physical_state, context.decision_period_us
            state = None if snapshot is None else self.vehicle.state(snapshot)
            if snapshot is None or state is None or period is None:
                raise ValueError(f"Vehicle {self.vehicle.vehicle_id!r} must be present at the start")
            nominal = lane_motion(state, self.scenario_map, period / 1e6, self.decision_steps)
            driven = self.maneuver.drive(nominal, self.limits, ego_side(state, snapshot.ego))
            context.record_output(MOTION_OUTPUT, motion_summary(nominal, driven))
            self.states = actor_states(nominal, driven)
        return self.vehicle.step(self.states, context.step)


__all__ = ['SharedManeuver']
