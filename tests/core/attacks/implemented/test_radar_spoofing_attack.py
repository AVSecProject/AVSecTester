"""Radar spoofing on a cloud with one real detection."""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from avsectester.attacks import OnlineContext
from avsectester.attacks.implemented.radar_spoofing_attack import RadarSpoofingAttack
from avsectester.attacks.implemented.radar_spoofing_attack.online import RadarGhost, SpoofedEchoes
from avsectester.attacks.insertion.placement import InsertionTarget, WorldPlacement
from avsectester.closed_loop.simulators.base import SensorView
from avsectester.data_types import ActorState, RosMessage, Unavailable
from avsectester.segments import ScenarioSegment
from tests.fakes import MemoryDataset

_POINT = np.dtype([(name, "f4") for name in ("x", "y", "z", "velocity")])
_EXACT = SpoofedEchoes(distance_error=0., velocity_error=0., spread_m=0., detections=2)


def reported(spoofer: tuple[float, float, float], time: float) -> np.ndarray:
    frames = MemoryDataset().frames("scene")
    segment = ScenarioSegment("scene", frames[0], frames[-1],
                              target=InsertionTarget(WorldPlacement(spoofer)))
    attack = RadarSpoofingAttack([RadarGhost(30., 10., 5.)], echoes=_EXACT, start_s=1.)
    action: Any = attack.create_runtime(segment, None, Unavailable("No map")).step(
        OnlineContext(0, "step", 50., 0))[0]
    message = RosMessage("sensor_msgs/msg/PointCloud2", {"data": np.zeros(1, dtype=_POINT)})
    view = SensorView("radar_front_center", message, None, None, {}, ActorState(np.eye(4)), 50. + time, 0,
                      sensor_from_world=np.eye(4))
    return action.apply(message, view).fields["data"]


def test_ghost_appears_in_the_direction_of_the_spoofer() -> None:
    spoofer = (60., 6., 0.)
    assert len(reported(spoofer, 0.)) == 1
    points = reported(spoofer, 3.)
    assert len(points) == 3
    assert np.allclose(np.hypot(points["x"], points["y"])[1:], 20.)
    assert np.allclose(points["y"][1:] / points["x"][1:], .1)
    assert np.allclose(points["velocity"][1:], -5.)
    late = reported(spoofer, 60.)
    assert np.allclose(np.hypot(late["x"], late["y"])[1:], 10.) and not late["velocity"].any()


def test_radar_does_not_receive_a_spoofer_outside_its_field_of_view() -> None:
    assert len(reported((10., 10., 0.), 3.)) == 1
    with pytest.raises(ValueError, match="distance_m"):
        RadarGhost(5., 10.)
