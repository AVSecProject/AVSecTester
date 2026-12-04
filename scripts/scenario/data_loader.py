"""Load a Stage-1 selection into the `ScenarioView`s the attack runs on.

Reuses the framework's existing loading (`ClosedLoopServices.scenario`) and only adds the
*select-by-metadata* option: given a selection file produced by `nurec_filter_scenes.py` (or the
CARLA sampler) and the matching dataset, it yields `ScenarioView`s for exactly the selected
scenarios, each paired with its recorded frame window. The attack's `metabuilder` then annotates
these views (Stage 2); no new scene abstraction is introduced.
"""
from __future__ import annotations

import json
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from avsectester.execution.frame_data_cache import FrameDataCache
from avsectester.execution.services import ClosedLoopServices, ScenarioView


@dataclass(frozen=True)
class LoadedScenario:
    """A selected scenario view plus its recorded frame window (``start``/``stop`` positions)."""
    view: ScenarioView
    start: int
    stop: int


def read_selection(path: str | Path) -> list[dict[str, Any]]:
    """Read a selection file's entries (``scenario_id`` + frame window)."""
    document = json.loads(Path(path).read_text())
    if document.get("format") != "avsectester.selection":
        raise ValueError("Selection file format must be avsectester.selection")
    return list(document["selections"])


@contextmanager
def load_selected(selection_path: str | Path, dataset: Any, simulator: Any, avstack: Any = None, *,
                  seed: int = 0, timing: Any = None) -> Iterator[list[LoadedScenario]]:
    """Yield the selected `ScenarioView`s for the entries in ``selection_path``.

    Reuses `ClosedLoopServices.scenario` per selected scenario; the services stay open for the
    duration of the ``with`` block so the views remain usable.
    """
    entries = read_selection(selection_path)
    kwargs = {} if timing is None else {"timing": timing}
    cache = FrameDataCache()
    with ExitStack() as resources:
        loaded: list[LoadedScenario] = []
        for entry in entries:
            services = resources.enter_context(
                ClosedLoopServices(dataset, simulator, avstack, cache, **kwargs))
            view = services.scenario(entry["scenario_id"], seed=seed)
            loaded.append(LoadedScenario(view, int(entry["start"]), int(entry["stop"])))
        yield loaded


__all__ = ["LoadedScenario", "read_selection", "load_selected"]
