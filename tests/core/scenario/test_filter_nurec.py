"""filter_nurec runs the scenario selector over a corpus and persists the matched segments.

Uses the in-memory stop-approach fakes, so it needs neither NuRec data nor a CARLA server.
"""
from avsectester.closed_loop.avstacks import DrivingAdapter
from avsectester.closed_loop.timing import HistoryRequirement
from avsectester.experiment.metadata_file import load_metadata
from avsectester.scenario.stop_sign_approach import SelectionSpec
from tests.fakes import ConstantAVStack, MemorySimulator, StopApproachDataset, stop_approach_map

from scripts.scenario import filter_nurec


def _adapter():
    return DrivingAdapter(lambda seed: ConstantAVStack(), history=HistoryRequirement(samples=16))


def _run(scenario_map):
    dataset = StopApproachDataset(scenario_map)
    return filter_nurec.filter_scenes(
        dataset, MemorySimulator(), _adapter(), SelectionSpec(), seed=0)


def test_selects_matching_scene():
    (result,) = _run(stop_approach_map())
    assert result.scenario_id == "scene"
    assert result.matched and len(result.segments) == 1
    assert result.segments[0].scenario_id == "scene"


def test_selects_without_requiring_a_stop():
    # Lightweight selection is permissive: a scene with no recorded stop still qualifies —
    # whether the attack works there is an evaluation question, not a selection gate.
    (result,) = filter_nurec.filter_scenes(
        StopApproachDataset(stop_approach_map(), stopped=False),
        MemorySimulator(), _adapter(), SelectionSpec(), seed=0)
    assert result.matched


def test_rejects_scene_without_the_target():
    # No stop-sign stop line in the map -> no match (the target kind is absent).
    (result,) = _run(stop_approach_map(line_kind="traffic_light"))
    assert not result.matched
    assert result.reasons


def test_write_selection_round_trips(tmp_path):
    out = tmp_path / "selected.metadata.json"
    count = filter_nurec.write_selection(
        _run(stop_approach_map()), out, dataset_type="tests.fakes:StopApproachDataset")
    assert count == 1 and out.is_file()
    segments = load_metadata(out)
    assert len(segments) == 1 and segments[0].scenario_id == "scene"
