"""Control a scripted CARLA vehicle from the latest full world snapshot."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from avsectester.data_types import ActorState, WorldSnapshot
from avsectester.datasets.implemented.carla.scripted_driving import DrivingTarget, ManeuverContext, ScriptedDriving
from avsectester.geometry.polylines import project_to_polyline
from avsectester.validation import require_positive_number

from .vehicles import _geometry


_THROTTLE_KP = .22
_THROTTLE_KI = .10
_BRAKE_KP = .26
_LEADER_LATERAL_LIMIT_M = 1.75
_ROUTE_END_DECELERATION_MPS2 = 3.0


def _wheel_geometry(actor: Any) -> tuple[float, float]:
    """Return the wheelbase in meters and the maximum front-wheel angle in radians."""
    geometry = _geometry(actor, actor.type_id)
    if geometry.wheelbase is None or geometry.max_steer_angle is None:
        raise ValueError("Scripted CARLA driving requires a vehicle with at least two wheels")
    maximum_angle = math.radians(geometry.max_steer_angle)
    require_positive_number(geometry.wheelbase, "Scripted CARLA vehicle wheelbase")
    require_positive_number(maximum_angle, "Scripted CARLA maximum wheel angle")
    return geometry.wheelbase, maximum_angle


class ScriptedDriver:
    """Drive one CARLA NPC along its route and apply its maneuvers in order."""

    def __init__(self, actor_id: str, driving: ScriptedDriving, native_actor: Any,
                 tick_s: float) -> None:
        self._actor_id = actor_id
        self._driving = driving
        self._actor = native_actor
        self._tick_s = tick_s
        self._target = DrivingTarget(driving.route, driving.speed_mps)
        self._set_route(self._target.route)
        self._trigger_times: list[float | None] = [None] * len(driving.maneuvers)
        self._next_maneuver = 0
        self._speed_integral = 0.
        self._geometry: tuple[float, float] | None = None

    def control(self, state: WorldSnapshot, scenario_time_s: float) -> tuple[float, float, float]:
        """Apply at most one maneuver and return throttle, native steer and brake."""
        self._trigger_maneuver(state, scenario_time_s)
        actor = state.actors[self._actor_id]
        assert actor.velocity is not None
        speed = math.hypot(*actor.velocity[:2])
        _, _, progress = project_to_polyline(self._route, actor.pose[:2, 3])
        steer = self._steer(actor, progress, speed)
        desired_speed = self._desired_speed(state, actor, progress)
        throttle, brake = self._speed_control(desired_speed, speed)
        return throttle, steer, brake

    def _set_route(self, route: tuple[tuple[float, float, float], ...]) -> None:
        self._route = np.asarray(route)[:, :2]
        lengths = np.linalg.norm(np.diff(self._route, axis=0), axis=1)
        self._distances = np.r_[0., np.cumsum(lengths)]

    def _trigger_maneuver(self, state: WorldSnapshot, scenario_time_s: float) -> None:
        index = self._next_maneuver
        if index == len(self._driving.maneuvers):
            return
        maneuver = self._driving.maneuvers[index]
        context = ManeuverContext(self._actor_id, state)
        if not maneuver.when.holds(context):
            return
        target = self._target
        for action in maneuver.then:
            target = action.apply(target, context)
        if target.route != self._target.route:
            self._set_route(target.route)
        if target.speed_mps != self._target.speed_mps:
            self._speed_integral = 0.
        self._target = target
        self._trigger_times[index] = scenario_time_s
        self._next_maneuver += 1

    def _steer(self, actor: ActorState, progress: float, speed: float) -> float:
        if self._geometry is None:
            self._geometry = _wheel_geometry(self._actor)
        wheelbase, max_angle = self._geometry
        preview = max(5., speed)
        distance = min(progress + preview, self._distances[-1])
        target = np.array([np.interp(distance, self._distances, axis) for axis in self._route.T])
        x, y = (target - actor.pose[:2, 3]) @ actor.pose[:2, :2]
        angle = math.atan2(y, x)
        steer = -math.atan(2. * wheelbase * math.sin(angle) / preview) / max_angle
        return float(np.clip(steer, -1., 1.))

    def _desired_speed(self, state: WorldSnapshot, actor: ActorState, progress: float) -> float:
        remaining = max(0., self._distances[-1] - progress)
        end_speed = math.sqrt(2. * _ROUTE_END_DECELERATION_MPS2 * remaining)
        target = min(self._target.speed_mps, end_speed)
        nearest = math.inf
        gap = math.inf
        others = (state.ego, *(other for identity, other in state.actors.items()
                              if identity != self._actor_id))
        for other in others:
            if other is None or other.category != "vehicle" or other.extent is None:
                continue
            position = other.pose[:2, 3]
            projection, _, distance = project_to_polyline(self._route, position)
            if not progress < distance < nearest:
                continue
            if np.linalg.norm(projection - position) <= _LEADER_LATERAL_LIMIT_M:
                nearest = distance
                gap = distance - progress - .5 * ((0. if actor.extent is None else actor.extent[0])
                                                  + other.extent[0])
        return min(target, max(0., (gap - self._driving.minimum_gap_m)
                               / self._driving.time_headway_s))

    def _speed_control(self, target: float, speed: float) -> tuple[float, float]:
        if target == 0. and speed <= .05:
            self._speed_integral = 0.
            return 0., 1.
        error = target - speed
        if error < 0.:
            self._speed_integral = 0.
            return 0., min(1., -_BRAKE_KP * error)
        effort = _THROTTLE_KP * error + _THROTTLE_KI * self._speed_integral
        if effort < 1.:
            self._speed_integral += error * self._tick_s
        return min(1., effort), 0.

    def report(self) -> list[float | None]:
        """Return the scene time of each maneuver, with None for one still pending."""
        return self._trigger_times.copy()
