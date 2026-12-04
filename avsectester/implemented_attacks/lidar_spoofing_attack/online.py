"""Online phase of the LiDAR spoofing attack.

The per-case physical-constraint model and the fake vehicle's candidate points are built
once here, so this run's single inter-frame range error and the injected geometry are fixed for
the whole run. Every decision returns a :class:`.action.LidarSpoofSensorAction` for the target
LiDAR sensor; with ``active_for_us=0`` it applies to the single LiDAR frame of that decision,
writing the chosen-pattern spoofed points into the captured cloud before the driving system's
perception runs. The stateful model draws fresh per-point inner-frame errors on each frame.
"""
from avsectester.attack.runtime import AttackRuntime

from .action import LidarSpoofSensorAction


class LidarSpoofingAttackRuntime(AttackRuntime):
    """Hold the per-case model and candidate points, and inject them on every decision."""

    def __init__(self, attack, segment):
        self.attack = attack
        self.model = attack.build_model(segment)
        self.candidate_xyz, self.candidate_intensity = attack.build_candidates(segment)

    def step(self, context):
        return (LidarSpoofSensorAction(
            sensor=self.attack.sensor, model=self.model,
            candidate_xyz=self.candidate_xyz, candidate_intensity=self.candidate_intensity,
            active_for_us=0),)


__all__ = [
    'LidarSpoofingAttackRuntime',
]
