"""Selection assigns complete scenarios and records any intentional exclusions."""

from collections import Counter

import pytest

from avsectester.selection import select_segments
from avsectester.selection.builtin import WindowSelector
from tests.fakes import MemoryDataset, MemorySimulator


def test_random_partition(tmp_path):
    dataset = MemoryDataset(scenario_ids=("a", "b", "c", "d", "e"))
    selector = WindowSelector(decision_steps=2, max_segments=2)

    def run(name, split):
        return select_segments(
            dataset, MemorySimulator(), selector, tmp_path / name, split=split,
            dataset_configuration={}, selection_configuration={},
        )

    ratios = {"train": 0.5, "validation": 0.25, "test": 0.25, "seed": 7}
    first = run("first.json", {"random": ratios})
    assert first.segments == run("repeated.json", {"random": ratios}).segments
    assert first.segments != run("different-seed.json", {"random": {**ratios, "seed": 8}}).segments
    assert first.selection_configuration["split"] == {"random": ratios}
    assert first.parts == {"train": {"scenarios": 3, "segments": 6},
                           "validation": {"scenarios": 1, "segments": 2},
                           "test": {"scenarios": 1, "segments": 2}}
    assert set(Counter((item.scenario_id, item.part) for item in first.segments).values()) == {2}
    with pytest.raises(ValueError, match="sum to 1"):
        run("bad-ratio.json", {"random": {"train": 0.2, "test": 0.7}})
    with pytest.raises(ValueError, match="split.random.train"):
        run("negative-ratio.json", {"random": {"train": -0.2, "test": 1.2}})
    with pytest.raises(ValueError, match="positive ratio but no selected scenarios"):
        run("empty-part.json", {"random": {"train": 0.99, "test": 0.01}})
    with pytest.raises(ValueError, match="exactly one of random or manual"):
        run("ambiguous.json", {"random": ratios, "manual": {"train": ["a"]}})


def test_manual_partition(tmp_path):
    class SelectNonempty(WindowSelector):
        def select(self, view):
            if view.scenario_id == "empty":
                view.record_reason("No eligible frames")
                return ()
            return super().select(view)

    def run(split):
        return select_segments(
            MemoryDataset(scenario_ids=("a", "b", "empty")), MemorySimulator(),
            SelectNonempty(decision_steps=2, max_segments=1), tmp_path / "manual.json",
            split={"manual": split}, dataset_configuration={}, selection_configuration={},
        )

    with pytest.raises(ValueError, match="unknown scenario 'unknown'"):
        run({"train": ["unknown"]})
    with pytest.raises(ValueError, match="listed more than once"):
        run({"train": ["a"], "test": ["a"]})
    with pytest.raises(ValueError, match="listed scenarios but no selected segments"):
        run({"train": ["a"], "test": ["empty"]})
    document = run({"train": ["a"], "test": ["b"]})
    assert [(item.scenario_id, item.part) for item in document.segments] == [("a", "train"), ("b", "test")]
    assert [(item.scenario_id, item.status) for item in document.selections] == [
        ("a", "selected"), ("b", "selected"), ("empty", "skipped"),
    ]
    assert document.selections[-1].reasons == ("Not listed in the manual split",)
