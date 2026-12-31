"""The attacked vehicle: one that the scenario already contains, or an injected mesh."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np

from avsectester.attacks.actor_actions import SetActorState
from avsectester.attacks.insertion import InsertObject, MoveObject
from avsectester.attacks.runtime import WorldAttackAction
from avsectester.data_types import ActorState, WorldSnapshot
from avsectester.datasets import ScenarioStart
from avsectester.geometry.poses import validated_transform
from avsectester.rendering import Harmonizer, MeshAsset

_INJECTED_ID = "attack_vehicle"
# Smallest distance between two route points. Removes the position noise of a stationary ego.
_ROUTE_SPACING_M = .5


class AttackedVehicle(ABC):
    """How one kind of vehicle is observed, moved and driven without the attack."""

    vehicle_id: str
    in_scenario: bool
    'Whether the vehicle is present without the attack.'

    @abstractmethod
    def state(self, snapshot: WorldSnapshot) -> ActorState | None:
        """Return the vehicle's recorded state, or None when it is absent."""

    @abstractmethod
    def nominal_states(self, observed: Sequence[ActorState], start: ScenarioStart,
                       time_step: float, decision_steps: int) -> Sequence[ActorState]:
        """Return the motion without the attack. ``observed`` holds the clean run's states."""

    @abstractmethod
    def setup(self, states: Sequence[ActorState]) -> tuple[WorldAttackAction, ...]:
        """Return the actions before the first capture."""

    @abstractmethod
    def step(self, states: Sequence[ActorState], index: int) -> tuple[WorldAttackAction, ...]:
        """Return the actions of one decision."""


@dataclass(frozen=True)
class ScenarioVehicle(AttackedVehicle):
    """An existing actor, whose nominal motion is its motion in the clean run."""

    vehicle_id: str
    in_scenario = True

    def state(self, snapshot: WorldSnapshot) -> ActorState | None:
        return snapshot.actors.get(self.vehicle_id)

    def nominal_states(self, observed: Sequence[ActorState], start: ScenarioStart,
                       time_step: float, decision_steps: int) -> Sequence[ActorState]:
        return observed

    def setup(self, states: Sequence[ActorState]) -> tuple[WorldAttackAction, ...]:
        return ()

    def step(self, states: Sequence[ActorState], index: int) -> tuple[WorldAttackAction, ...]:
        return (SetActorState(self.vehicle_id, states[index]),)


@dataclass(frozen=True)
class InjectedVehicle(AttackedVehicle):
    """A mesh that nominally drives beside the recorded ego route at constant speed."""

    asset: MeshAsset
    harmonizer: Harmonizer | None
    world_from_object: np.ndarray
    speed_mps: float | None
    vehicle_id = _INJECTED_ID
    in_scenario = False

    def state(self, snapshot: WorldSnapshot) -> ActorState | None:
        return snapshot.objects.get(self.vehicle_id)

    def nominal_states(self, observed: Sequence[ActorState], start: ScenarioStart,
                       time_step: float, decision_steps: int) -> Sequence[ActorState]:
        speed = self.speed_mps
        if speed is None:
            velocity = start.recorded_ego[start.frame.position].velocity
            if velocity is None:
                raise ValueError("speed_mps is required when the recording has no ego velocity")
            speed = math.hypot(*velocity[:2])
        route = np.stack([np.asarray(state.pose)[:3, 3] for state in start.recorded_ego])
        poses = _poses_beside(route, validated_transform(self.world_from_object),
                              speed * time_step * np.arange(decision_steps + 1))
        return tuple(ActorState(pose, (0., 0., 0.), self.asset.category, self.asset.extent)
                     for pose in poses)

    def setup(self, states: Sequence[ActorState]) -> tuple[WorldAttackAction, ...]:
        velocity = states[0].velocity
        assert velocity is not None
        return (InsertObject(self.vehicle_id, self.asset, states[0].pose,
                             harmonizer=self.harmonizer, velocity=velocity),)

    def step(self, states: Sequence[ActorState], index: int) -> tuple[WorldAttackAction, ...]:
        return (MoveObject(self.vehicle_id, states[index + 1].pose),)


def _poses_beside(route: np.ndarray, start: np.ndarray, distances: np.ndarray) -> list[np.ndarray]:
    """Move ``start`` along the route, keeping its lateral offset, height above it and tilt."""
    kept = [0]
    for index in range(1, len(route)):
        if np.linalg.norm(route[index, :2] - route[kept[-1], :2]) >= _ROUTE_SPACING_M:
            kept.append(index)
    if len(kept) < 2:
        raise ValueError("An injected vehicle requires a recorded ego route with motion")
    points = route[kept]
    steps = np.diff(points[:, :2], axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    arc = np.r_[0., np.cumsum(lengths)]
    segment_yaws = np.unwrap(np.arctan2(steps[:, 1], steps[:, 0]))
    middles = (arc[:-1] + arc[1:]) / 2
    along = np.clip(((start[:2, 3] - points[:-1, :2]) * steps).sum(axis=1) / lengths ** 2, 0., 1.)
    nearest = int(np.linalg.norm(points[:-1, :2] + along[:, None] * steps - start[:2, 3],
                                 axis=1).argmin())
    tangent = steps[nearest] / lengths[nearest]
    origin = arc[nearest] + (start[:2, 3] - points[nearest, :2]) @ tangent
    foot = points[nearest, :2] + (origin - arc[nearest]) * tangent
    offset = float((start[:2, 3] - foot) @ (-tangent[1], tangent[0]))

    def on_route(distance: float) -> tuple[np.ndarray, float]:
        yaw = float(np.interp(distance, middles, segment_yaws))
        point = np.array([np.interp(distance, arc, axis) for axis in points.T])
        beyond = distance - float(np.clip(distance, 0., arc[-1]))
        point[:2] += beyond * np.array([math.cos(yaw), math.sin(yaw)])
        return point, yaw

    first, first_yaw = on_route(origin)
    poses = []
    for distance in distances:
        point, yaw = on_route(origin + distance)
        cosine, sine = math.cos(yaw - first_yaw), math.sin(yaw - first_yaw)
        pose = start.copy()
        pose[:3, :3] = np.array([[cosine, -sine, 0.], [sine, cosine, 0.], [0., 0., 1.]]) @ start[:3, :3]
        pose[:2, 3] = point[:2] + offset * np.array([-math.sin(yaw), math.cos(yaw)])
        pose[2, 3] = start[2, 3] + point[2] - first[2]
        poses.append(pose)
    return poses
