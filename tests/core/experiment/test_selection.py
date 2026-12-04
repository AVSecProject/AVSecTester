"""Stage-1 selection file, the metadata.select config field, and the engine's scene restriction."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from avsectester.experiment import selection
from avsectester.experiment.config import MetadataConfiguration
from avsectester.experiment.engine import _selection_scenarios


def _write(tmp_path, ids_with_windows):
    selections = [selection.SceneSelection(sid, start, stop) for sid, start, stop in ids_with_windows]
    path = tmp_path / "s.selection.json"
    selection.write_selection(selections, path, dataset_type="tests.fakes:MemoryDataset")
    return path


def test_selection_round_trip(tmp_path):
    path = _write(tmp_path, [("b", 10, 30), ("a", 0, 5), ("b", 40, 60)])
    loaded = selection.read_selection(path)
    assert [(s.scenario_id, s.start, s.stop) for s in loaded] == [("b", 10, 30), ("a", 0, 5), ("b", 40, 60)]
    # ids are de-duplicated in first-seen order
    assert selection.selected_scenario_ids(path) == ("b", "a")


def test_read_selection_rejects_foreign_format(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"format": "something.else", "selections": []}')
    with pytest.raises(ValueError, match="format"):
        selection.read_selection(bad)


def test_metadata_select_and_load_are_exclusive(tmp_path):
    (tmp_path / "s.json").write_text("{}")
    with pytest.raises(ValueError, match="select.*load|mutually exclusive"):
        MetadataConfiguration(load=tmp_path / "l.json", select=tmp_path / "s.json")
    # select alone resolves to an absolute path
    config = MetadataConfiguration(select=tmp_path / "s.json")
    assert config.select == (tmp_path / "s.json").resolve()


def _config(scenario_ids, select_path):
    dataset = SimpleNamespace(scenarios=lambda: [SimpleNamespace(id=i) for i in scenario_ids])
    return SimpleNamespace(dataset=dataset, metadata=SimpleNamespace(select=select_path))


def test_selection_scenarios_restricts_and_orders(tmp_path):
    path = _write(tmp_path, [("c", 0, 1), ("a", 0, 1)])
    scenarios, source = _selection_scenarios(_config(["a", "b", "c"], path))
    assert [s.id for s in scenarios] == ["c", "a"]  # file order, not dataset order
    assert source == {"select": str(path.resolve())}


def test_selection_scenarios_none_returns_all():
    scenarios, source = _selection_scenarios(_config(["a", "b"], None))
    assert [s.id for s in scenarios] == ["a", "b"]
    assert source is None


def test_selection_scenarios_rejects_unknown_id(tmp_path):
    path = _write(tmp_path, [("x", 0, 1)])
    with pytest.raises(ValueError, match="absent from the dataset"):
        _selection_scenarios(_config(["a", "b"], path))
