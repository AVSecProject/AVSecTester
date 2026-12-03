"""The standalone, lightweight stop-sign approach selector.

Selection is permissive: it picks scenes where the ego route comes near a stop-sign stop line,
and produces the labels the attack consumes. It does not gate on a recorded stop, facing, or
history — that robustness is the attack's to earn at evaluation.
"""
import numpy as np
import pytest

from avsectester.closed_loop.avstacks import DrivingAdapter
from avsectester.closed_loop.timing import HistoryRequirement
from avsectester.execution.services import ClosedLoopServices, ScenarioView
from avsectester.scenario.spec import SelectionSpec
from avsectester.scenario.stop_sign_approach import select_approaches
from tests.fakes import ConstantAVStack, MemorySimulator, StopApproachDataset, stop_approach_map


@pytest.fixture
def approach_view():
    scopes = []

    def create(*, stopped=True, **map_kwargs):
        dataset = StopApproachDataset(stop_approach_map(**map_kwargs), stopped=stopped)
        adapter = DrivingAdapter(lambda seed: ConstantAVStack(), history=HistoryRequirement(samples=16))
        scope = ClosedLoopServices(dataset, MemorySimulator(), adapter)
        scope.__enter__()
        scopes.append(scope)
        return ScenarioView("scene", scope, 0)

    yield create
    for scope in reversed(scopes):
        scope.close()


def test_selects_approach_with_attack_labels(approach_view):
    view = approach_view()
    (segment,) = select_approaches(view, SelectionSpec())
    assert segment.scenario_id == "scene"
    assert segment.start.position < segment.stop.position
    data = segment.user_data
    # the labels the stop-sign patch consumes are all present
    for key in ("sign_id", "sign_pose", "sign_extent", "sign_native_category",
                "route_points", "recorded_stop_frame", "line_route_distance_m"):
        assert key in data
    np.testing.assert_array_equal(data["sign_pose"],
                                  view.scenario_map().traffic_controls["sign"].pose)
    assert tuple(data["sign_extent"]) == (.05, .8, .8)
    assert data["stop_line_lane_ids"] == ["lane"]
    # the closest approach is near the stop line, within the loose range
    assert data["line_route_distance_m"] <= SelectionSpec().near_line_m


def test_permissive_without_a_recorded_stop(approach_view):
    # No sub-0.5 m/s stop in the recording -> still selected (strictness is evaluation's job).
    assert select_approaches(approach_view(stopped=False), SelectionSpec())


def test_rejects_when_target_kind_absent(approach_view):
    # The map's only stop line is a traffic light, so a stop-sign scenario finds nothing.
    view = approach_view(line_kind="traffic_light")
    assert select_approaches(view, SelectionSpec()) == []
    assert view.reasons
