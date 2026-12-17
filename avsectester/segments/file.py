"""Read and write the versioned JSON contract for selected scenario windows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields, is_dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from avsectester.datasets.base import FrameReference
from avsectester.serialization import DEFAULT_REGISTRY
from avsectester.type_paths import import_type_path, split_type_path

from .records import ScenarioSegment, SelectionRecord, validate_segments
from .targets import SegmentTarget

_FORMAT = "avsectester.segments"
_VERSION = 1
_SEGMENT_FIELDS = {"scenario_id", "start", "stop", "target", "part"}
_FRAME_FIELDS = {"scenario_id", "position", "frame_id", "timestamp"}
_SELECTION_FIELDS = {"scenario_id", "status", "reasons"}
_TARGET_FIELDS = {"_avsectester_type", "type", "fields"}
_DOCUMENT_FIELDS = {
    "format", "version", "dataset_type", "dataset_configuration", "selection_configuration",
    "segments", "parts", "selections",
}


@dataclass(frozen=True)
class SegmentFile:
    """Validated segment file and its source digest.

    The partition counts describe the entire saved selection, regardless of which parts run.
    The dataset and selection descriptions describe the inputs as supplied to the selection.
    """

    path: Path
    sha256: str
    dataset_type: str
    dataset_configuration: Mapping[str, Any]
    selection_configuration: Mapping[str, Any]
    segments: tuple[ScenarioSegment, ...]
    parts: Mapping[str, Mapping[str, int]]
    selections: tuple[SelectionRecord, ...]


def _mapping(value: Any, name: str, fields: set[str] | None = None) -> dict[str, Any]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be an object with string keys")
    if fields is not None and value.keys() != fields:
        raise ValueError(f"{name} fields do not match. Missing {sorted(fields - value.keys())}, "
                         f"unknown {sorted(value.keys() - fields)}")
    return value


def _target_data(value: Any) -> Any:
    # Use the existing field encoding for nested records and escaped mappings.
    if isinstance(value, (list, tuple)):
        return [_target_data(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("target numbers must be finite")
    if (value is None or isinstance(value, (str, bool, int, float, Mapping))
            or is_dataclass(value) and not isinstance(value, type)):
        return DEFAULT_REGISTRY.encode(value, encode_child=_target_data)
    raise TypeError("target fields must use JSON values or nested dataclass records")


def _target_type(path: str) -> type[SegmentTarget]:
    try:
        cls = import_type_path(path)
    except (AttributeError, ImportError, TypeError, ValueError) as error:
        raise ValueError(f"Cannot import segment.target type {path!r}: {error}") from error
    if not isinstance(cls, type) or not issubclass(cls, SegmentTarget) or not is_dataclass(cls):
        raise ValueError(f"segment.target type {path!r} must be a SegmentTarget dataclass")
    return cls


def _target_field_names(cls: type[SegmentTarget]) -> tuple[str, ...]:
    if not is_dataclass(cls):
        raise TypeError("segment.target must be a dataclass")
    return tuple(item.name for item in fields(cls) if item.init)


def _encode_target_fields(target: SegmentTarget) -> dict[str, Any]:
    return {name: _target_data(getattr(target, name)) for name in _target_field_names(type(target))}


def _encode_target(target: SegmentTarget | None) -> dict[str, Any] | None:
    if target is None:
        return None
    cls = type(target)
    path = f"{cls.__module__}:{cls.__qualname__}"
    if _target_type(path) is not cls:
        raise ValueError(f"segment.target type {path!r} does not resolve to its original class")
    return {"_avsectester_type": "dataclass", "type": path, "fields": _encode_target_fields(target)}


def _decode_target(value: Any) -> SegmentTarget | None:
    if value is None:
        return None
    record = _mapping(value, "segment.target", _TARGET_FIELDS)
    if record["_avsectester_type"] != "dataclass":
        raise ValueError("segment.target must encode a dataclass")
    cls = _target_type(record["type"])
    raw = _mapping(record["fields"], "segment.target.fields", set(_target_field_names(cls)))
    target = cls(**{name: DEFAULT_REGISTRY.decode(item) for name, item in raw.items()})
    if _encode_target_fields(target) != raw:
        raise ValueError("segment.target fields do not match the constructed target")
    return target


def encode_segment(segment: ScenarioSegment) -> dict[str, Any]:
    """Encode one segment into the readable representation used by files and run records."""
    return {
        "scenario_id": segment.scenario_id,
        "start": _frame_fields(asdict(segment.start), "segment.start"),
        "stop": _frame_fields(asdict(segment.stop), "segment.stop"),
        "target": _encode_target(segment.target), "part": segment.part,
    }


def _frame_fields(value: Any, field: str) -> dict[str, Any]:
    frame = _mapping(value, field, _FRAME_FIELDS)
    if not isinstance(frame["scenario_id"], str) or not frame["scenario_id"].strip():
        raise ValueError(f"{field}.scenario_id must be nonempty text")
    if type(frame["position"]) is not int:
        raise ValueError(f"{field}.position must be an integer")
    if type(frame["frame_id"]) not in (int, str):
        raise ValueError(f"{field}.frame_id must be an integer or string")
    if type(frame["timestamp"]) not in (int, float):
        raise ValueError(f"{field}.timestamp must be a number")
    return frame


def decode_segment(value: Any) -> ScenarioSegment:
    """Read a trusted segment record with strict boundaries and an importable target type."""
    record = _mapping(value, "segment", _SEGMENT_FIELDS)
    return ScenarioSegment(
        record["scenario_id"], FrameReference(**_frame_fields(record["start"], "segment.start")),
        FrameReference(**_frame_fields(record["stop"], "segment.stop")),
        _decode_target(record["target"]), record["part"],
    )


def _counts(segments: Sequence[ScenarioSegment]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    seen: set[str] = set()
    for segment in segments:
        result = counts.setdefault(segment.part or "all", {"scenarios": 0, "segments": 0})
        result["segments"] += 1
        if segment.scenario_id not in seen:
            seen.add(segment.scenario_id)
            result["scenarios"] += 1
    return counts


def _check_selections(
    selections: Sequence[SelectionRecord], segments: Sequence[ScenarioSegment],
) -> None:
    scenarios = set()
    selected = {segment.scenario_id for segment in segments}
    for record in selections:
        if not isinstance(record, SelectionRecord):
            raise TypeError("selections must contain SelectionRecord values")
        if record.scenario_id in scenarios:
            raise ValueError(f"Duplicate selection record for scenario {record.scenario_id!r}")
        scenarios.add(record.scenario_id)
        if (record.status == "selected") != (record.scenario_id in selected):
            raise ValueError(f"Selection status disagrees with segments for {record.scenario_id!r}")
    if selected - scenarios:
        raise ValueError(f"Missing selection records for scenarios {sorted(selected - scenarios)}")


def _check_json_object_keys(value: Any) -> None:
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Segment file JSON objects require string keys")
        for item in value.values():
            _check_json_object_keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_json_object_keys(item)


def save_segments(
    segments: Sequence[ScenarioSegment], path: str | Path, *,
    dataset_type: str, dataset_configuration: Mapping[str, Any],
    selection_configuration: Mapping[str, Any], selections: Sequence[SelectionRecord],
) -> None:
    """Write a new segment file. An existing file always raises FileExistsError."""
    split_type_path(dataset_type)
    ordered = validate_segments(segments)
    _check_selections(selections, ordered)
    document = {
        "format": _FORMAT, "version": _VERSION, "dataset_type": dataset_type,
        "dataset_configuration": dict(dataset_configuration),
        "selection_configuration": dict(selection_configuration),
        "segments": [encode_segment(segment) for segment in ordered],
        "parts": _counts(ordered), "selections": [asdict(item) for item in selections],
    }
    _check_json_object_keys(document)
    text = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        complete = Path(directory) / "segments.json"
        complete.write_text(text, encoding="utf-8")
        os.link(complete, destination)


def _unique_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(items)
    if len(items) != len(result):
        raise ValueError("Duplicate key in a segment file object")
    return result


def _read_document(source: Path, payload: bytes) -> SegmentFile:
    def invalid_constant(constant: str) -> Any:
        raise ValueError(f"Invalid JSON number {constant}")

    def finite_float(number: str) -> float:
        value = float(number)
        if not math.isfinite(value):
            raise ValueError(f"Invalid JSON number {number}")
        return value

    document = _mapping(json.loads(payload, object_pairs_hook=_unique_object,
                                   parse_constant=invalid_constant, parse_float=finite_float),
                        "segment file", _DOCUMENT_FIELDS)
    if document["format"] != _FORMAT:
        raise ValueError(f"format must be {_FORMAT}")
    if type(document["version"]) is not int or document["version"] != _VERSION:
        raise ValueError(f"Unsupported segment file version. Expected {_VERSION}")
    dataset_type = document["dataset_type"]
    split_type_path(dataset_type)
    if not isinstance(document["segments"], list) or not isinstance(document["selections"], list):
        raise ValueError("segments and selections must be lists")
    decoded = []
    for index, item in enumerate(document["segments"]):
        try:
            decoded.append(decode_segment(item))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Segment {index}: {error}") from error
    segments = validate_segments(decoded)
    selections = tuple(SelectionRecord(**_mapping(item, "selection record", _SELECTION_FIELDS))
                       for item in document["selections"])
    _check_selections(selections, segments)
    parts = _mapping(document["parts"], "parts")
    for name, summary in parts.items():
        result = _mapping(summary, f"parts.{name}", {"scenarios", "segments"})
        if any(type(count) is not int for count in result.values()):
            raise ValueError(f"parts.{name} counts must be integers")
    if parts != _counts(segments):
        raise ValueError("part counts disagree with the selected segments")
    return SegmentFile(
        source, sha256(payload).hexdigest(), dataset_type,
        _mapping(document["dataset_configuration"], "dataset_configuration"),
        _mapping(document["selection_configuration"], "selection_configuration"),
        segments, parts, selections,
    )


def load_segments(path: str | Path) -> SegmentFile:
    """Read and validate a trusted segment file without opening the dataset."""
    source = Path(path).resolve()
    payload = source.read_bytes()
    try:
        return _read_document(source, payload)
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError(f"{source}: {error}") from error


__all__ = ["SegmentFile", "decode_segment", "encode_segment", "load_segments", "save_segments"]
