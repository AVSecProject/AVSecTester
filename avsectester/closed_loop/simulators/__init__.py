"""Simulator interfaces, whose concrete implementations are imported from their own modules."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base import (
        ClockSnapshot, DecisionInterval, DeploymentPlan, FrameDataSequence, Initialization,
        RecordedAcquisition, SensorGeometry, SensorView, Simulator, SimulatorRuntime,
        UnsupportedStartError,
    )


__all__ = [
    'Simulator',
    'SimulatorRuntime',
    'SensorView',
    'SensorGeometry',
    'ClockSnapshot',
    'DecisionInterval',
    'DeploymentPlan',
    'Initialization',
    'RecordedAcquisition',
    'FrameDataSequence',
    'UnsupportedStartError',
]


def __getattr__(name: str):
    # ROS relays import messages on Python 3.10 without loading the experiment runtime.
    if name in __all__:
        value = getattr(import_module(".base", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
