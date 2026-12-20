"""Selected targets and source provenance round-trip through readable JSON."""

from dataclasses import dataclass, replace
from hashlib import sha256
import json

import numpy as np
import pytest

from avsectester.attacks.insertion.placement import AttachedPlacement, InsertionTarget
from avsectester.data_types import Unavailable
from avsectester.segments import (
    SelectionRecord, SegmentTarget, StopSignTarget, WorldPoseTarget, load_segments, resolve_stop_sign, save_segments,
    validate_segments,
)
from tests.fakes import MemoryDataset, dataset_segments, stop_approach_map, write_test_segments


@dataclass(frozen=True)
class CustomTarget(SegmentTarget):
    """An extension target carrying a lane and user-defined attributes."""

    lane: int
    attributes: dict[str, str]


def test_segment_file(tmp_path):
    dataset = MemoryDataset(decision_steps=8)
    segments = tuple(
        replace(segment, target=target, part="test") for segment, target in zip(
            dataset_segments(dataset, max_segments=4),
            (StopSignTarget("sign", "line", 1, 25.), InsertionTarget(AttachedPlacement("lead")),
             WorldPoseTarget(tuple(map(tuple, np.eye(4)))),
             CustomTarget(3, {"_avsectester_type": "annotation", "_avsectester_keys": "annotation"})),
            strict=True,
        )
    )
    path = tmp_path / "segments.json"
    write_test_segments(path, dataset, segments)
    payload = path.read_bytes()
    records = json.loads(payload)
    assert records["format"] == "avsectester.segments"
    assert records["segments"][2]["target"]["fields"]["world_from_object"][3] == [0, 0, 0, 1]
    saved = load_segments(path)
    assert saved.segments == segments
    assert saved.parts == {"test": {"scenarios": 1, "segments": 4}}
    assert saved.sha256 == sha256(payload).hexdigest()
    with pytest.raises(FileExistsError):
        write_test_segments(path, dataset, segments)
    assert path.read_bytes() == payload

    text = payload.decode().replace('"lane": 3', '"lane": 1e999')
    path.write_text(text)
    with pytest.raises(ValueError, match="Invalid JSON number 1e999"):
        load_segments(path)


@pytest.mark.parametrize(("field", "value", "message"), [
    (("format",), "example", "format must be avsectester.segments"),
    (("version",), 2, "Unsupported segment file version"),
    (("version",), True, "Unsupported segment file version"),
    (("unknown",), 0, "unknown .*unknown"),
    (("segments", 0, "extra"), 1, "unknown .*extra"),
    (("segments", 0, "start", "unknown"), 1, "unknown .*unknown"),
    (("segments", 0, "start", "scenario_id"), True, r"start.scenario_id must be nonempty text"),
    (("segments", 0, "start", "position"), True, r"start.position must be an integer"),
    (("segments", 0, "start", "frame_id"), True, r"start.frame_id must be an integer or string"),
    (("segments", 0, "start", "timestamp"), "0", r"start.timestamp must be a number"),
    (("segments", 0, "target", "extra"), 1, "unknown .*extra"),
    (("segments", 0, "target", "type"), "avsectester.datasets:FrameReference", "SegmentTarget dataclass"),
    (("segments", 0, "target", "fields", "unexpected"), True, "unknown .*unexpected"),
    (("selections", 0, "extra"), 1, "unknown .*extra"),
    (("selections", 0, "status"), "skipped", "Selection status disagrees"),
    (("selections",), [], "Missing selection records"),
    (("parts", "all", "segments"), 9, "part counts disagree"),
])
def test_segment_file_rejects_invalid_records(tmp_path, field, value, message):
    dataset = MemoryDataset()
    segment, = dataset_segments(dataset, max_segments=1)
    segment = replace(segment, target=StopSignTarget("sign", "line", 1, 25.))
    path = tmp_path / "invalid.json"
    write_test_segments(path, dataset, (segment,))
    document = json.loads(path.read_text())
    record = document
    for name in field[:-1]:
        record = record[name]
    record[field[-1]] = value
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match=message):
        load_segments(path)


def test_segment_file_rejects_duplicate_keys(tmp_path):
    dataset = MemoryDataset()
    path = tmp_path / "duplicate.json"
    write_test_segments(path, dataset, dataset_segments(dataset))
    path.write_text(path.read_text().replace('"version": 1', '"version": 1, "version": 1'))
    with pytest.raises(ValueError, match="Duplicate key"):
        load_segments(path)


@pytest.mark.parametrize("value", [{1: "numeric key"}, {"value": object()}, {"value": float("nan")}])
def test_segment_file_refuses_non_json_values(tmp_path, value):
    dataset = MemoryDataset()
    segment, = dataset_segments(dataset, max_segments=1)
    path = tmp_path / "non-json.json"
    with pytest.raises((TypeError, ValueError)):
        save_segments(
            (segment,), path, dataset_type=f"{type(dataset).__module__}:{type(dataset).__qualname__}",
            dataset_configuration={"metadata": value}, selection_configuration={},
            selections=(SelectionRecord(segment.scenario_id, "selected"),),
        )
    assert not path.exists()


@pytest.mark.parametrize(("field", "message"), [
    ("frame_id", r"segment.start.frame_id must be an integer or string"),
    ("timestamp", r"segment.start.timestamp must be a number"),
])
def test_save_segments_rejects_boolean_frame_fields(tmp_path, field, message):
    dataset = MemoryDataset()
    segment, = dataset_segments(dataset, max_segments=1)
    start = replace(segment.start, **{field: False})
    path = tmp_path / "segments.json"
    with pytest.raises(ValueError, match=message):
        write_test_segments(path, dataset, (replace(segment, start=start),))
    assert not path.exists()


def test_segment_collection_rules():
    dataset = MemoryDataset(scenario_ids=("first", "second"), decision_steps=8)
    first, second = dataset_segments(dataset, max_segments=1)
    with pytest.raises(ValueError, match="Segment 1 .*repeats an earlier segment"):
        validate_segments((first, first))
    other_target = replace(first, target=StopSignTarget("sign", "line", 1, 25.))
    assert validate_segments((first, other_target, second)) == (first, other_target, second)
    with pytest.raises(ValueError, match="conflicts with its scenario's part"):
        validate_segments((replace(first, part="train"), replace(other_target, part="test")))
    with pytest.raises(ValueError, match="all partitioned or all unpartitioned"):
        validate_segments((replace(first, part="train"), second))


def test_scenario_segment_constraints():
    dataset = MemoryDataset(scenario_ids=("first", "second"))
    first, second = dataset_segments(dataset, max_segments=1)
    with pytest.raises(ValueError, match="nonempty text"):
        replace(first, scenario_id=" ")
    with pytest.raises(TypeError, match="frame references"):
        replace(first, stop=1)
    with pytest.raises(ValueError, match="belong to its scenario"):
        replace(first, stop=second.stop)
    with pytest.raises(ValueError, match="stop must follow start"):
        replace(first, stop=first.start)
    with pytest.raises(TypeError, match="must be a SegmentTarget"):
        replace(first, target="target")
    with pytest.raises(ValueError, match="Unknown part"):
        replace(first, part="other")
    with pytest.raises(ValueError, match="recorded_stop_frame must be within"):
        replace(first, target=StopSignTarget("sign", "line", first.stop.position + 1, 25.))


def test_world_pose_target_requires_rigid_transform():
    with pytest.raises(ValueError, match="finite 4x4 matrix"):
        WorldPoseTarget(((1., 0.), (0., 1.)))
    with pytest.raises(ValueError, match="right-handed rigid pose"):
        WorldPoseTarget(tuple(map(tuple, np.diag((-1., 1., 1., 1.)))))


def test_resolve_stop_sign_returns_control_and_line():
    scenario_map = stop_approach_map()
    target = StopSignTarget("sign", "line", 58, 60.)
    assert resolve_stop_sign(target, scenario_map) == (
        scenario_map.traffic_controls["sign"], scenario_map.stop_lines["line"],
    )
    missing = resolve_stop_sign(replace(target, stop_line_id="missing"), scenario_map)
    assert isinstance(missing, Unavailable)
    assert "Stop line 'missing' is absent" in missing.reason
