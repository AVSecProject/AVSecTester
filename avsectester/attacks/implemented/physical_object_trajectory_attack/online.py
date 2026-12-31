"""Drive the attacked vehicle along its prepared trajectory."""
from collections.abc import Sequence

from avsectester.attacks import AttackRuntime, OnlineContext
from avsectester.attacks.runtime import WorldAttackAction
from avsectester.data_types import ActorState

from .vehicle import AttackedVehicle


class PhysicalObjectTrajectoryRuntime(AttackRuntime):
    def __init__(self, vehicle: AttackedVehicle, states: Sequence[ActorState]) -> None:
        self.vehicle, self.states = vehicle, tuple(states)

    def setup(self, context: OnlineContext) -> tuple[WorldAttackAction, ...]:
        return self.vehicle.setup(self.states)

    def step(self, context: OnlineContext) -> tuple[WorldAttackAction, ...]:
        return self.vehicle.step(self.states, context.step)
