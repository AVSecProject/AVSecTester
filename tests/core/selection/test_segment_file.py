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
    path.write_text(payload.decode().replace('"version": 1', '"version": 2'))
    with pytest.raises(ValueError, match="Unsupported segment file version"):
        load_segments(path)
    path.write_text(payload.decode().replace('"part": "test"', '"part": "test", "extra": 1'))
    with pytest.raises(ValueError, match="unknown .*extra"):
        load_segments(path)
    path.write_text(payload.decode().replace('"segments": 4', '"segments": 9'))
    with pytest.raises(ValueError, match="part counts disagree"):
        load_segments(path)

    rejected = tmp_path / "rejected.json"
    with pytest.raises(ValueError, match="not JSON compliant"):
        save_segments(
            segments, rejected, dataset_type=records["dataset_type"],
            dataset_configuration={"metadata": float("nan")}, selection_configuration={},
            selections=(SelectionRecord("scene", "selected"),),
        )
    assert not rejected.exists()
    boolean_start = replace(segments[0].start, frame_id=False)
    with pytest.raises(ValueError, match=r"segment.start.frame_id must be an integer or string"):
        write_test_segments(rejected, dataset, (replace(segments[0], start=boolean_start),))
    assert not rejected.exists()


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
    segment, = dataset_segments(MemoryDataset(), max_segments=1)
    with pytest.raises(ValueError, match="stop must follow start"):
        replace(segment, stop=segment.start)
    with pytest.raises(ValueError, match="Unknown part"):
        replace(segment, part="other")
    with pytest.raises(ValueError, match="recorded_stop_frame must be within"):
        replace(segment, target=StopSignTarget("sign", "line", segment.stop.position + 1, 25.))


def test_resolve_stop_sign_returns_control_and_line():
    scenario_map = stop_approach_map()
    target = StopSignTarget("sign", "line", 58, 60.)
    assert resolve_stop_sign(target, scenario_map) == (
        scenario_map.traffic_controls["sign"], scenario_map.stop_lines["line"],
    )
    missing = resolve_stop_sign(replace(target, stop_line_id="missing"), scenario_map)
    assert isinstance(missing, Unavailable)
    assert "Stop line 'missing' is absent" in missing.reason
