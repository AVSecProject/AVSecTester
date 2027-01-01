"""GNSS spoofing beside one straight lane."""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from avsectester.attacks import OnlineContext
from avsectester.attacks.implemented.gnss_spoofing_attack import GnssSpoofingAttack
from avsectester.attacks.implemented.gnss_spoofing_attack.metrics import LaneDeparture
from avsectester.attacks.implemented.gnss_spoofing_attack.online import OffsetProfile
from avsectester.closed_loop.simulators.base import SensorView
from avsectester.data_types import ActorState, RosMessage, Unavailable, WorldSnapshot
from avsectester.evaluation import ComparisonGroup
from avsectester.maps import Lane, ScenarioMap
from avsectester.runlog import RunLog, StepRecord
from avsectester.segments import ScenarioSegment
from tests.fakes import MemoryDataset


def straight_road() -> ScenarioMap:
    def line(y: float) -> np.ndarray:
        return np.array([[0., y, 0.], [100., y, 0.]])
    return ScenarioMap(lanes={"lane": Lane("lane", line(0.), line(1.75), line(-1.75))})


def vehicle(y: float, speed: float = 5.) -> ActorState:
    pose = np.eye(4)
    pose[:3, 3] = (10., y, 0.)
    return ActorState(pose, velocity=(speed, 0., 0.))


def segment() -> ScenarioSegment:
    frames = MemoryDataset().frames("scene")
    return ScenarioSegment("scene", frames[0], frames[-1])


def test_offset_grows_once_the_vehicle_follows() -> None:
    attack = GnssSpoofingAttack(direction="right", profile=OffsetProfile(
        offset_m=1., trigger_deviation_m=.3, growth=2., max_offset_m=3.))
    with pytest.raises(ValueError, match="scenario map"):
        attack.create_runtime(segment(), None, Unavailable("No map"))
    runtime = attack.create_runtime(segment(), None, straight_road())
    action: Any = runtime.step(OnlineContext(0, "step", 0., 0))[0]

    def reported(time: float, state: ActorState) -> float:
        fields = {"pose": {"pose": {"position": {"x": 0., "y": 0., "z": 0.}}}}
        message = RosMessage("geometry_msgs/msg/PoseWithCovarianceStamped", fields)
        view = SensorView("gnss", message, None, None, {}, state, time, 0)
        return action.apply(message, view).fields["pose"]["pose"]["position"]["y"]

    assert reported(0., vehicle(.1, speed=1.)) == 0.
    assert reported(1., vehicle(.1)) == -1.
    assert reported(2., vehicle(.4)) == -1.
    assert reported(3., vehicle(.2)) == -2.
    assert reported(9., vehicle(.2)) == -3.


def test_lane_departure_compares_with_the_clean_run() -> None:
    def run(*offsets: float) -> RunLog:
        states = [WorldSnapshot(.1 * index, index, vehicle(y), 5., {}, ego=vehicle(y))
                  for index, y in enumerate(offsets)]
        return RunLog(steps=[StepRecord(step=index, physical_pre=state, physical_post=state)
                             for index, state in enumerate(states)])
    values = LaneDeparture().evaluate(ComparisonGroup(
        segment(), 0, {"clean": run(0., .2), "spoofed": run(0., -2.)}, scenario_map=straight_road()))
    assert np.isclose(values["clean"]["max_lane_offset"], .2)
    assert values["clean"]["left_road"] is False
    assert values["spoofed"]["success"] is True
