"""data_loader turns a Stage-1 selection into selected ScenarioViews (reusing existing loading)."""
from avsectester.closed_loop.avstacks import DrivingAdapter
from avsectester.closed_loop.timing import HistoryRequirement
from avsectester.implemented_attacks.stop_sign_patch_attack import StopSignPatchAttack
from tests.fakes import ConstantAVStack, MemorySimulator, StopApproachDataset, stop_approach_map

from scripts.scenario import data_loader, nurec_filter_scenes


def _adapter():
    return DrivingAdapter(lambda seed: ConstantAVStack(), history=HistoryRequirement(samples=16))


def test_loads_selected_views_and_window(tmp_path):
    dataset = StopApproachDataset(stop_approach_map())
    selections = nurec_filter_scenes.filter_scenes(dataset, MemorySimulator(), _adapter(), seed=0)
    out = tmp_path / "sel.selection.json"
    nurec_filter_scenes.write_selection(selections, out, dataset_type="tests.fakes:StopApproachDataset")

    with data_loader.load_selected(out, dataset, MemorySimulator(), _adapter(), seed=0) as loaded:
        (item,) = loaded
        assert item.view.scenario_id == "scene"
        assert item.start < item.stop
        # the loaded view feeds Stage 2 unchanged: the attack's metabuilder annotates it
        (segment,) = StopSignPatchAttack().build_metadata(item.view)
        assert segment.user_data["sign_id"]
