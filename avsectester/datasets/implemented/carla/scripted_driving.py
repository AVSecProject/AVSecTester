"""Serializable driving targets and conditional maneuvers for CARLA recipe vehicles."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from numbers import Real
import math

import numpy as np

from avsectester.data_types import WorldSnapshot
from avsectester.validation import require_nonnegative_number, require_positive_number


def _point(value, dimensions: int, name: str) -> tuple:
    if (not isinstance(value, (list, tuple, np.ndarray))
            or (isinstance(value, np.ndarray) and value.ndim != 1)
            or len(value) != dimensions
            or any(isinstance(axis, bool) or not isinstance(axis, Real)
                   or not math.isfinite(axis) for axis in value)):
        raise ValueError(f"{name} requires {dimensions} finite coordinates")
    return tuple(map(float, value))


def _route(value) -> tuple[tuple[float, float, float], ...]:
    if (not isinstance(value, (list, tuple, np.ndarray))
            or (isinstance(value, np.ndarray) and value.ndim != 2)
            or len(value) < 2):
        raise ValueError("route requires at least two finite XYZ points")
    return tuple(_point(point, 3, "route point") for point in value)


@dataclass(frozen=True)
class ManeuverContext:
    """The controlled actor's identity and the last complete world snapshot."""

    actor_id: str
    state: WorldSnapshot


@dataclass(frozen=True)
class DrivingTarget:
    """World route in meters and a nonnegative target speed in meters per second."""

    route: tuple[tuple[float, float, float], ...]
    speed_mps: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "route", _route(self.route))
        require_nonnegative_number(self.speed_mps, "speed_mps")


class ManeuverCondition(ABC):
    """A trigger whose subclass must be a dataclass with fields as constructor parameters."""

    @abstractmethod
    def holds(self, context: ManeuverContext) -> bool:
        """Return whether to trigger the next maneuver using the complete world snapshot."""
        ...


class ManeuverAction(ABC):
    """A target change whose subclass must be a dataclass with fields as constructor parameters."""

    @abstractmethod
    def apply(self, target: DrivingTarget, context: ManeuverContext) -> DrivingTarget:
        """Return the new target without changing the world snapshot."""
        ...


@dataclass(frozen=True)
class Maneuver:
    """Apply one or more target changes in order when the condition holds."""

    when: ManeuverCondition
    then: tuple[ManeuverAction, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.when, ManeuverCondition):
            raise TypeError("when requires a ManeuverCondition")
        if (not isinstance(self.then, (tuple, list))
                or any(not isinstance(action, ManeuverAction) for action in self.then)):
            raise TypeError("then requires a sequence of ManeuverAction objects")
        if not self.then:
            raise ValueError("then requires at least one ManeuverAction")
        object.__setattr__(self, "then", tuple(self.then))


@dataclass(frozen=True)
class ScriptedDriving:
    """Follow an explicit world route and stop at its end.

    Use sequential maneuvers and time-gap following. Speed is both the initial and target speed,
    in meters per second. The positive headway is in seconds. The nonnegative minimum gap is
    the distance between bumpers in meters.
    """

    route: tuple[tuple[float, float, float], ...]
    speed_mps: float
    time_headway_s: float = 1.5
    minimum_gap_m: float = 2.0
    maneuvers: tuple[Maneuver, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "route", _route(self.route))
        require_nonnegative_number(self.speed_mps, "speed_mps")
        require_positive_number(self.time_headway_s, "time_headway_s")
        require_nonnegative_number(self.minimum_gap_m, "minimum_gap_m")
        if not isinstance(self.maneuvers, (tuple, list)) or any(
                not isinstance(maneuver, Maneuver) for maneuver in self.maneuvers):
            raise TypeError("maneuvers requires a sequence of Maneuver objects")
        object.__setattr__(self, "maneuvers", tuple(self.maneuvers))


@dataclass(frozen=True)
class AheadOfEgo(ManeuverCondition):
    """Trigger when this actor is at least the given distance ahead in ego coordinates."""

    distance_m: float

    def __post_init__(self) -> None:
        require_nonnegative_number(self.distance_m, "distance_m")

    def holds(self, context: ManeuverContext) -> bool:
        ego = context.state.ego
        actor = context.state.actors.get(context.actor_id)
        if ego is None or actor is None:
            return False
        offset = np.asarray(actor.pose)[:3, 3] - np.asarray(ego.pose)[:3, 3]
        return bool(offset @ np.asarray(ego.pose)[:3, 0] >= self.distance_m)


@dataclass(frozen=True)
class EgoNear(ManeuverCondition):
    """Trigger within the given planar distance of a point in world coordinates."""

    point: tuple[float, float]
    distance_m: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "point", _point(self.point, 2, "point"))
        require_nonnegative_number(self.distance_m, "distance_m")

    def holds(self, context: ManeuverContext) -> bool:
        ego = context.state.ego
        return ego is not None and math.dist(np.asarray(ego.pose)[:2, 3], self.point) <= self.distance_m


@dataclass(frozen=True)
class FollowRoute(ManeuverAction):
    """Set the target route in canonical world coordinates."""

    route: tuple[tuple[float, float, float], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "route", _route(self.route))

    def apply(self, target: DrivingTarget, context: ManeuverContext) -> DrivingTarget:
        return replace(target, route=self.route)


@dataclass(frozen=True)
class SetSpeed(ManeuverAction):
    """Set the nonnegative target speed in meters per second."""

    speed_mps: float

    def __post_init__(self) -> None:
        require_nonnegative_number(self.speed_mps, "speed_mps")

    def apply(self, target: DrivingTarget, context: ManeuverContext) -> DrivingTarget:
        return replace(target, speed_mps=self.speed_mps)


__all__ = [
    "ScriptedDriving", "Maneuver", "ManeuverCondition", "ManeuverAction", "ManeuverContext",
    "DrivingTarget", "AheadOfEgo", "EgoNear", "FollowRoute", "SetSpeed",
]
