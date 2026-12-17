"""Shared scenario windows, typed targets and their portable selection file."""

from .records import Part, ScenarioSegment, SelectionRecord, validate_segments
from .file import SegmentFile, decode_segment, encode_segment, load_segments, save_segments
from .targets import SegmentTarget, StopSignTarget, WorldPoseTarget, resolve_stop_sign

__all__ = [
    "Part", "ScenarioSegment", "SegmentFile", "SegmentTarget",
    "SelectionRecord", "StopSignTarget", "WorldPoseTarget", "decode_segment", "encode_segment",
    "load_segments", "resolve_stop_sign", "save_segments", "validate_segments",
]
