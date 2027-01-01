"""Radar spoofing on an empty list of tracks."""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from avsectester.attacks import OnlineContext
from avsectester.attacks.implemented.radar_spoofing_attack import RadarSpoofingAttack
from avsectester.attacks.implemented.radar_spoofing_attack.online import RADAR_TRACKS, RadarGhost
from avsectester.closed_loop.simulators.base import SensorView
from avsectester.data_types import ActorState, RosMessage, Unavailable
from avsectester.segments import ScenarioSegment
from tests.fakes import MemoryDataset

_VECTOR = [(axis, "f8") for axis in "xyz"]
_TRACK: Any = np.dtype([
    ("uuid", [("uuid", "u1", (16,))]), ("position", _VECTOR), ("velocity", _VECTOR),
    ("acceleration", _VECTOR), ("size", _VECTOR), ("classification", "u2"),
    *((f"{name}_covariance", "f4", (6,)) for name in ("position", "velocity", "acceleration", "size"))])


def test_ghost_approaches_and_stays_in_front_of_the_radar() -> None:
    frames = MemoryDataset().frames("scene")
    attack = RadarSpoofingAttack([RadarGhost(30., 10., 5.), RadarGhost(30., 10., 5., azimuth_deg=90.)],
                                 start_s=1.)
    runtime = attack.create_runtime(ScenarioSegment("scene", frames[0], frames[-1]), None,
                                    Unavailable("No map"))
    action: Any = runtime.step(OnlineContext(0, "step", 0., 0))[0]

    def reported(time: float) -> np.ndarray:
        message = RosMessage(RADAR_TRACKS, {"tracks": np.zeros(1, dtype=_TRACK)})
        view = SensorView("radar_front_center", message, None, None, {}, ActorState(np.eye(4)), time, 0)
        return action.apply(message, view).fields["tracks"]

    assert len(reported(0.)) == 1
    tracks = reported(3.)
    assert len(tracks) == 3 and len({bytes(row["uuid"]["uuid"]) for row in tracks}) == 3
    assert np.allclose(tracks["position"]["x"], [0., 20., 0.])
    assert np.allclose(tracks["position"]["y"], [0., 0., 20.])
    assert tracks["velocity"]["x"][1] == -5.
    late = reported(60.)
    assert late["position"]["x"][1] == 10. and late["velocity"]["x"][1] == 0.
    with pytest.raises(ValueError, match="distance_m"):
        RadarGhost(5., 10.)
