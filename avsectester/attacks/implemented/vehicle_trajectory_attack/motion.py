"""Kinematic motion model, feasibility limits and control perturbation of the attacked vehicle."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
import math

import numpy as np

from avsectester.attacks.optimization import AdversarialSample, Perturbation
from avsectester.data_types import ActorState
from avsectester.validation import require_positive_number

# Feedback that returns the vehicle to its nominal trajectory: critically damped, 0.5 rad/s.
_POSITION_GAIN = .25
_VELOCITY_GAIN = 1.
# Below this speed, curvature is not observable from the nominal motion.
_MIN_CURVATURE_SPEED_MPS = 1.
# Window that suppresses simulator jitter in the estimated nominal controls.
_SMOOTHING_S = .5
_SCALE_ITERATIONS = 12


@dataclass(frozen=True)
class MotionLimits:
    """Bounds on the driven trajectory.

    ``max_deviation_m`` bounds the horizontal distance to the nominal position at the same time and
    ``max_heading_deviation_deg`` the difference from the nominal heading. With their defaults, a
    car in the center of a 3.5 m wide lane crosses the lane line by about 0.2 m at most.
    The other limits bound the motion model's controls. ``max_jerk_mps3`` applies separately to
    longitudinal and lateral acceleration.
    """

    max_deviation_m: float = 1.
    max_heading_deviation_deg: float = 5.
    max_acceleration_mps2: float = 3.
    max_deceleration_mps2: float = 6.
    max_lateral_acceleration_mps2: float = 3.
    max_curvature_per_m: float = .2
    max_jerk_mps3: float = 10.

    def __post_init__(self) -> None:
        for item in fields(self):
            require_positive_number(getattr(self, item.name), item.name)


class NominalMotion:
    """The motion of one vehicle without the attack, sampled once per decision."""

    def __init__(self, states: Sequence[ActorState], time_step: float) -> None:
        require_positive_number(time_step, "time_step")
        if len(states) < 2:
            raise ValueError("Nominal motion requires at least two states")
        self.states, self.time_step = tuple(states), float(time_step)
        poses = np.stack([np.asarray(state.pose, dtype=float) for state in states])
        self.positions = poses[:, :2, 3]
        self.yaws = np.unwrap(np.arctan2(poses[:, 1, 0], poses[:, 0, 0]))
        headings = np.stack([np.cos(self.yaws), np.sin(self.yaws)], axis=1)
        velocity = np.gradient(self.positions, self.time_step, axis=0)
        self.speeds = np.maximum(self._smooth((velocity * headings).sum(axis=1)), 0.)
        self.accelerations = self._smooth(np.gradient(self.speeds, self.time_step))
        yaw_rates = self._smooth(np.gradient(self.yaws, self.time_step))
        self.curvatures = np.where(self.speeds >= _MIN_CURVATURE_SPEED_MPS,
                                   yaw_rates / np.maximum(self.speeds, _MIN_CURVATURE_SPEED_MPS), 0.)

    def __len__(self) -> int:
        return len(self.states)

    def _smooth(self, values: np.ndarray) -> np.ndarray:
        half = min(int(round(_SMOOTHING_S / self.time_step / 2)), (len(values) - 1) // 2)
        if half == 0:
            return values
        padded = np.pad(values, half, mode="edge")
        return np.convolve(padded, np.full(2 * half + 1, 1. / (2 * half + 1)), mode="valid")


@dataclass(frozen=True)
class DrivenMotion:
    """The motion model's states and controls, sampled like the nominal motion."""

    positions: np.ndarray
    yaws: np.ndarray
    speeds: np.ndarray
    accelerations: np.ndarray
    lateral_accelerations: np.ndarray


def drive(nominal: NominalMotion, limits: MotionLimits, acceleration: np.ndarray,
          lateral_acceleration: np.ndarray) -> DrivenMotion:
    """Follow the nominal motion with added control offsets, in m/s^2 per decision.

    A kinematic bicycle model integrates acceleration and curvature from the nominal start state.
    Its controls are the nominal controls, the offsets and a feedback that returns the vehicle to
    the nominal trajectory once the offsets end. Every control respects ``limits``. Offsets have
    shape ``(..., decisions)``. Leading axes hold independent candidates.
    """
    shape, dt = acceleration.shape, nominal.time_step
    positions = np.empty((*shape, 2))
    yaws, speeds, longitudinal, lateral = (np.empty(shape) for _ in range(4))
    x = np.full(shape[:-1], nominal.positions[0, 0])
    y = np.full(shape[:-1], nominal.positions[0, 1])
    yaw, speed = np.full(shape[:-1], nominal.yaws[0]), np.full(shape[:-1], nominal.speeds[0])
    change = limits.max_jerk_mps3 * dt
    forward = np.full(shape[:-1], nominal.accelerations[0])
    sideways = speed ** 2 * nominal.curvatures[0]
    for index in range(shape[-1]):
        heading = nominal.yaws[index]
        cosine, sine = math.cos(heading), math.sin(heading)
        error_x, error_y = x - nominal.positions[index, 0], y - nominal.positions[index, 1]
        ahead, left = error_x * cosine + error_y * sine, error_y * cosine - error_x * sine
        wanted = (nominal.accelerations[index] + acceleration[..., index] - _POSITION_GAIN * ahead
                  - _VELOCITY_GAIN * (speed - nominal.speeds[index]))
        wanted = np.minimum(np.maximum(wanted, forward - change), forward + change)
        forward = np.minimum(np.maximum(wanted, -limits.max_deceleration_mps2),
                             limits.max_acceleration_mps2)
        wanted = (speed ** 2 * nominal.curvatures[index] + lateral_acceleration[..., index]
                  - _POSITION_GAIN * left - _VELOCITY_GAIN * speed * np.sin(yaw - heading))
        wanted = np.minimum(np.maximum(wanted, sideways - change), sideways + change)
        bound = np.minimum(limits.max_lateral_acceleration_mps2,
                           speed ** 2 * limits.max_curvature_per_m)
        sideways = np.minimum(np.maximum(wanted, -bound), bound)
        positions[..., index, 0], positions[..., index, 1] = x, y
        yaws[..., index], speeds[..., index] = yaw, speed
        longitudinal[..., index], lateral[..., index] = forward, sideways
        following = np.maximum(0., speed + forward * dt)
        distance = (speed + following) / 2 * dt
        # The limit on curvature makes the lateral acceleration vanish with the speed.
        turn = sideways / np.maximum(speed, 1e-6) ** 2 * distance
        x, y = x + distance * np.cos(yaw + turn / 2), y + distance * np.sin(yaw + turn / 2)
        yaw, speed = yaw + turn, following
    return DrivenMotion(positions, yaws, speeds, longitudinal, lateral)


def deviations(nominal: NominalMotion, driven: DrivenMotion) -> np.ndarray:
    """Return the horizontal distance to the nominal position at every decision, in meters."""
    return np.linalg.norm(driven.positions - nominal.positions, axis=-1)


def heading_deviations(nominal: NominalMotion, driven: DrivenMotion) -> np.ndarray:
    """Return the absolute difference from the nominal heading at every decision, in degrees."""
    return np.degrees(np.abs(driven.yaws - nominal.yaws))


def within_limits(nominal: NominalMotion, limits: MotionLimits, driven: DrivenMotion) -> np.ndarray:
    """Return whether each candidate respects the deviation and heading limits."""
    return ((deviations(nominal, driven).max(axis=-1) <= limits.max_deviation_m)
            & (heading_deviations(nominal, driven).max(axis=-1) <= limits.max_heading_deviation_deg))


def actor_states(nominal: NominalMotion, driven: DrivenMotion) -> tuple[ActorState, ...]:
    """Return world states with the driven horizontal motion and the nominal height and tilt."""
    states = []
    for index, state in enumerate(nominal.states):
        turn = driven.yaws[index] - nominal.yaws[index]
        cosine, sine = math.cos(turn), math.sin(turn)
        pose = np.asarray(state.pose, dtype=float).copy()
        pose[:3, :3] = np.array([[cosine, -sine, 0.], [sine, cosine, 0.], [0., 0., 1.]]) @ pose[:3, :3]
        pose[:2, 3] = driven.positions[index]
        states.append(replace(state, pose=pose))
    moves = np.diff(np.stack([state.pose[:3, 3] for state in states]), axis=0) / nominal.time_step
    moves = np.concatenate([moves, moves[-1:]])
    return tuple(replace(state, velocity=(float(move[0]), float(move[1]), float(move[2])))
                 for state, move in zip(states, moves))


def _peak_jerk(accelerations: np.ndarray, time_step: float) -> float:
    """Return the largest jerk averaged over a moving window of 0.5 s."""
    width = min(max(1, round(.5 / time_step)), len(accelerations) - 1)
    return float(np.abs(accelerations[width:] - accelerations[:-width]).max() / (width * time_step))


def motion_summary(nominal: NominalMotion, driven: DrivenMotion) -> dict[str, float]:
    """Return the largest deviations, accelerations and jerks of one driven trajectory."""
    return {
        "max_deviation_m": float(deviations(nominal, driven).max()),
        "max_heading_deviation_deg": float(heading_deviations(nominal, driven).max()),
        "max_acceleration_mps2": float(driven.accelerations.max()),
        "max_deceleration_mps2": float(-driven.accelerations.min()),
        "max_lateral_acceleration_mps2": float(np.abs(driven.lateral_accelerations).max()),
        "peak_longitudinal_jerk_mps3": _peak_jerk(driven.accelerations, nominal.time_step),
        "peak_lateral_jerk_mps3": _peak_jerk(driven.lateral_accelerations, nominal.time_step),
    }


def require_feasible_nominal(nominal: NominalMotion, limits: MotionLimits) -> None:
    """Raise when the motion model cannot follow the nominal motion within the limits."""
    zero = np.zeros(len(nominal))
    if not within_limits(nominal, limits, drive(nominal, limits, zero, zero)):
        raise ValueError("The motion limits do not allow the vehicle's nominal trajectory")


def largest_scale(nominal: NominalMotion, limits: MotionLimits, offsets: np.ndarray) -> np.ndarray:
    """Return the factor in [0, 1] that brings each offset pair within the deviation limits.

    ``offsets`` has shape ``(..., 2, decisions)``. Its rows are acceleration and lateral
    acceleration in m/s^2. Leading axes hold independent candidates.
    """
    def feasible(values: np.ndarray) -> np.ndarray:
        return within_limits(nominal, limits, drive(nominal, limits, *np.moveaxis(values, -2, 0)))

    low = feasible(offsets).astype(float)
    high = np.ones_like(low)
    for _ in range(_SCALE_ITERATIONS):
        if (low == high).all():
            break
        middle = (low + high) / 2
        fits = feasible(middle[..., None, None] * offsets)
        low, high = np.where(fits, middle, low), np.where(fits, high, middle)
    return low


class ControlPerturbation(Perturbation):
    """Search acceleration offsets at evenly spaced times, scaled to the deviation limits.

    The variable has shape ``(2, knots)`` with values in [-1, 1]. Its rows scale
    ``acceleration_mps2`` and ``lateral_acceleration_mps2``. Offsets are interpolated linearly and
    are zero before ``start_s``.
    """

    def __init__(self, nominal: NominalMotion, limits: MotionLimits, *, knot_spacing_s: float,
                 acceleration_mps2: float, lateral_acceleration_mps2: float,
                 start_s: float = 0.) -> None:
        self.nominal, self.limits = nominal, limits
        self.amplitudes = np.array([acceleration_mps2, lateral_acceleration_mps2])
        self.times = np.arange(len(nominal)) * nominal.time_step
        if not 0 <= start_s < self.times[-1]:
            raise ValueError("start_s must lie within the nominal motion")
        self.knots = np.linspace(start_s, self.times[-1], max(
            2, math.ceil((self.times[-1] - start_s) / knot_spacing_s) + 1))
        # Linear interpolation between the knots, as a matrix of shape (knots, decisions).
        self.weights = np.stack([np.interp(self.times, self.knots, row)
                                 for row in np.eye(len(self.knots))]) * (self.times >= start_s)
        require_feasible_nominal(nominal, limits)

    def init(self) -> np.ndarray:
        return np.zeros((2, len(self.knots)))

    def drive(self, delta: np.ndarray) -> DrivenMotion:
        """Return the motion for variables of shape ``(..., 2, knots)`` without projecting them."""
        return drive(self.nominal, self.limits, *np.moveaxis(self._offsets(delta), -2, 0))

    def _offsets(self, delta: np.ndarray) -> np.ndarray:
        return self.amplitudes[:, None] * (delta @ self.weights)

    def project(self, delta: np.ndarray) -> np.ndarray:
        """Clip to [-1, 1], then shrink each candidate until the deviation limits hold.

        Leading axes hold independent candidates.
        """
        value = np.asarray(delta, dtype=float)
        if value.shape[-2:] != (2, len(self.knots)) or not np.isfinite(value).all():
            raise ValueError("Control offsets must be finite with shape (..., 2, knots)")
        value = np.clip(value, -1., 1.)
        scale = largest_scale(self.nominal, self.limits, self._offsets(value))
        return scale[..., None, None] * value

    def states(self, delta: np.ndarray) -> tuple[ActorState, ...]:
        """Return the world states that realize one projected variable."""
        return actor_states(self.nominal, self.drive(delta))

    def apply(self, sample: AdversarialSample, delta: np.ndarray) -> tuple[ActorState, ...]:
        return self.states(delta)


__all__ = ['MotionLimits']
