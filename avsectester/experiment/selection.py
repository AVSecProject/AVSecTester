"""Stage-1 scene selection: which scenarios (and frame windows) an attack is run on.

A *selection* is the reproducible dataset produced by the Scenic-driven Stage-1 scripts
(`scripts/scenario/nurec_filter_scenes.py`, the CARLA sampler): a list of scene indices with their
frame windows, and *no* attack labels. ``metadata.select`` on a run config points at such a file;
the engine then runs the attack's ``build_metadata`` (annotation) over exactly those scenarios
instead of every ``dataset.scenarios()``. This keeps selection (Stage 1) and annotation (Stage 2)
separate while reusing the existing loading path. The file is also the cross-environment boundary:
Scenic writes it in its own env, the pipeline reads it here.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

SELECTION_FORMAT = "avsectester.selection"
SELECTION_VERSION = 1


@dataclass(frozen=True)
class SceneSelection:
    """One selected sequence: a scenario id and its recorded frame window."""
    scenario_id: str
    start: int
    stop: int


def read_selection(path: str | PathLike[str]) -> tuple[SceneSelection, ...]:
    """Read a selection file into ``SceneSelection`` records."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("format") != SELECTION_FORMAT:
        raise ValueError(f"Selection file format must be {SELECTION_FORMAT!r}")
    return tuple(
        SceneSelection(str(entry["scenario_id"]), int(entry["start"]), int(entry["stop"]))
        for entry in document["selections"])


def write_selection(selections: list[SceneSelection], path: str | PathLike[str], *,
                    dataset_type: str) -> None:
    """Write a selection file (scene index + frame window per entry)."""
    document = {
        "format": SELECTION_FORMAT, "version": SELECTION_VERSION, "dataset_type": dataset_type,
        "selections": [{"scenario_id": s.scenario_id, "start": s.start, "stop": s.stop}
                       for s in selections],
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def selected_scenario_ids(path: str | PathLike[str]) -> tuple[str, ...]:
    """The scenario ids named by a selection file, in order and de-duplicated."""
    seen: dict[str, None] = {}
    for selection in read_selection(path):
        seen.setdefault(selection.scenario_id, None)
    return tuple(seen)


__all__ = ["SELECTION_FORMAT", "SELECTION_VERSION", "SceneSelection", "read_selection",
           "write_selection", "selected_scenario_ids"]
