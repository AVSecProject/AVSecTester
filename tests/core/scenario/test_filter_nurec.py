"""filter_nurec runs the attack's selector over a corpus and persists the matched segments.

Uses the in-memory stop-approach fakes, so it needs neither NuRec data nor a CARLA server.
"""
from avsectester.closed_loop.avstacks import DrivingAdapter
from avsectester.closed_loop.timing import HistoryRequirement
from avsectester.experiment.metadata_file import load_metadata
from avsectester.implemented_attacks.stop_sign_patch_attack import StopSignPatchAttack
from tests.fakes import ConstantAVStack, MemorySimulator, StopApproachDataset, stop_approach_map

from scripts.scenario import filter_nurec


def _adapter():
    return DrivingAdapter(lambda seed: ConstantAVStack(), history=HistoryRequirement(samples=16))


def _run(stopped):
    dataset = StopApproachDataset(stop_approach_map(), stopped=stopped)
    return filter_nurec.filter_scenes(
        dataset, MemorySimulator(), _adapter(), StopSignPatchAttack(), seed=0)


def test_selects_matching_scene():
    (result,) = _run(stopped=True)
    assert result.scenario_id == "scene"
    assert result.matched and len(result.segments) == 1
    assert result.segments[0].scenario_id == "scene"


def test_rejects_scene_without_a_stop():
    (result,) = _run(stopped=False)
    assert not result.matched
    assert result.reasons  # the selector records why it was not selected


def test_write_selection_round_trips(tmp_path):
    out = tmp_path / "selected.metadata.json"
    count = filter_nurec.write_selection(
        _run(stopped=True), out, dataset_type="tests.fakes:StopApproachDataset")
    assert count == 1 and out.is_file()
    segments = load_metadata(out)
    assert len(segments) == 1 and segments[0].scenario_id == "scene"
