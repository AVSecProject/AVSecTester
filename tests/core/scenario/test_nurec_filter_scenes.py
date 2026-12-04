"""Stage-1 NuRec filter: scene/frame selection on the in-memory stop-approach fakes."""
import json

from avsectester.closed_loop.avstacks import DrivingAdapter
from avsectester.closed_loop.timing import HistoryRequirement
from tests.fakes import ConstantAVStack, MemorySimulator, StopApproachDataset, stop_approach_map

from scripts.scenario import nurec_filter_scenes


def _adapter():
    return DrivingAdapter(lambda seed: ConstantAVStack(), history=HistoryRequirement(samples=16))


def _filter(scenario_map):
    dataset = StopApproachDataset(scenario_map)
    return nurec_filter_scenes.filter_scenes(dataset, MemorySimulator(), _adapter(), seed=0)


def test_selects_scene_and_window():
    (selection,) = _filter(stop_approach_map())
    assert selection.scenario_id == "scene"
    assert selection.start < selection.stop


def test_rejects_scene_without_the_target():
    assert _filter(stop_approach_map(line_kind="traffic_light")) == []


def test_write_selection_round_trips(tmp_path):
    selections = _filter(stop_approach_map())
    out = tmp_path / "sel.selection.json"
    nurec_filter_scenes.write_selection(selections, out, dataset_type="tests.fakes:StopApproachDataset")
    doc = json.loads(out.read_text())
    assert doc["format"] == nurec_filter_scenes.SELECTION_FORMAT
    assert doc["selections"][0]["scenario_id"] == "scene"
