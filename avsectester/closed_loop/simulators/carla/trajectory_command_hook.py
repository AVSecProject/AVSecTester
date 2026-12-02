"""Command-stage hook: realize a planned trajectory on CARLA with pure-pursuit tracking.

``CarlaSimulatorRuntime`` consumes only actuator commands (throttle/brake/steer). A driving
system that plans a rig-frame trajectory --- such as ``RuleBasedAVStack`` --- therefore cannot
drive a plain CARLA run directly: the command-compatibility check fails. Attaching this hook at
the ``command`` stage satisfies that seam. Each trajectory command is converted into an actuator
command by the shared :class:`TrajectoryTracker` (pure-pursuit steering + speed PID), using the
ego's measured world pose and speed and the CARLA vehicle's wheel geometry. Actuator commands
(e.g. a prescribed brake, or a stack that already outputs actuation) pass through unchanged.

Attach it from a run config::

    hooks:
      - stage: command
        type: avsectester.closed_loop.simulators.carla.trajectory_command_hook:TrajectoryCommandHook

This mirrors the conversion the ``carla_nurec`` simulator does internally, so a trajectory stack
behaves the same on a built CARLA town as on a NuRec-rendered scene.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from avsectester.data_types import Control

from .trajectory_tracking import TrajectoryTracker
from .vehicles import _geometry


class TrajectoryCommandHook:
    """Convert a rig-frame trajectory command into a CARLA actuator command."""

    def __init__(self, tracker: TrajectoryTracker | None = None) -> None:
        if tracker is not None and not isinstance(tracker, TrajectoryTracker):
            raise TypeError("tracker must be a TrajectoryTracker or None")
        self.tracker = tracker if tracker is not None else TrajectoryTracker()
        self._geometry: Any = None

    def reset(self, context: Any) -> None:
        """Reset the tracker's PID/steering state and cached geometry for a fresh run."""
        self.tracker.reset()
        self._geometry = None

    def _vehicle_geometry(self, context: Any):
        if self._geometry is None:
            actor = context.native["simulator_runtime"]["actors"]["ego"]
            self._geometry = _geometry(actor, "ego")
        if self._geometry.wheelbase is None or self._geometry.max_steer_angle is None:
            raise ValueError("Ego vehicle geometry lacks a wheelbase or steering limit for tracking")
        return self._geometry

    def transform(self, control: Control | None, context: Any) -> Control | None:
        """Return an actuator command tracking ``control.trajectory``; pass actuation through."""
        if control is None or control.trajectory is None or len(control.trajectory) == 0:
            return control

        ego = context.physical_state.ego
        if ego is None:
            raise ValueError("Trajectory tracking needs the ego world state at the command stage")
        pose = np.asarray(ego.pose, dtype=float)
        position = pose[:3, 3]
        yaw = math.atan2(float(pose[1, 0]), float(pose[0, 0]))
        speed = float(np.linalg.norm(ego.velocity)) if ego.velocity is not None else 0.0

        # Control.trajectory is rig-frame (x forward, y left) at absolute microsecond stamps.
        xyz, _, timestamps = zip(*control.trajectory)
        rig = np.asarray(xyz, dtype=float)
        world = (pose @ np.c_[rig, np.ones(len(rig))].T).T[:, :3]
        times = np.asarray(timestamps, dtype=np.int64)
        if len(world) == 1:
            # A single waypoint cannot define a speed; hold it for one interval (→ coast/stop).
            world = np.vstack((world, world[-1]))
            times = np.r_[times, times[-1] + 1]

        geometry = self._vehicle_geometry(context)
        dt = float(getattr(context.simulator_runtime, "decision_time_step", 0.05))
        # Rebase the clock to the trajectory's own first stamp: the tracker uses only time
        # differences (for the target speed), so this is independent of the simulation epoch.
        return self.tracker.command(
            world, times, position, yaw, speed, int(times[0]), dt,
            wheelbase_m=float(geometry.wheelbase),
            max_wheel_angle_deg=float(geometry.max_steer_angle),
        )
