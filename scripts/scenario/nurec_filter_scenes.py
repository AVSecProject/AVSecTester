"""Stage 1 (NuRec): filter a corpus by a scenario, recording the selected scenes and frames.

The `.scenic` scenario works as a *filter* over collected NuRec recordings: this script scans each
scene and keeps the sequences whose initial state satisfies the scenario, recording only the scene
index and the start/end frame ids. That index list is the reproducible dataset; `data_loader.py`
turns it into `ScenarioView`s, and the attack's `metabuilder` annotates them (Stage 2). Selection
here is deliberately lightweight (a geometric match, no attack labels and no success gates) — it is
not the attack's metabuilder, which only annotates.

Reads only the `ScenarioView` (ego route + `ScenarioMap`), so it needs no CARLA server. The match
parameters below describe the scenario's requirement (target kind + approach range); a future
`scenic_select_spec` step can derive them from a `.scenic` using Scenic's parser.

Usage (project env; the NuRec dataset must be present):
    python scripts/scenario/nurec_filter_scenes.py configs/runs/nurec_stop_sign_patch_modular_2601.yaml \
        --out selected/nurec_stop_sign.selection.json
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from avsectester.data_types import Unavailable
from avsectester.execution.frame_data_cache import FrameDataCache
from avsectester.execution.services import ClosedLoopServices

SELECTION_FORMAT = "avsectester.selection"
SELECTION_VERSION = 1


@dataclass(frozen=True)
class Selection:
    """One selected sequence: a scene index and its frame window."""
    scenario_id: str
    start: int
    stop: int


def _line_distances(route_xy: np.ndarray, line_xy: np.ndarray) -> np.ndarray:
    """Horizontal distances from each route point to a stop-line polyline (self-contained)."""
    vectors = np.diff(line_xy, axis=0)
    squared = np.einsum("ij,ij->i", vectors, vectors)
    fractions = np.divide(
        np.einsum("psd,sd->ps", route_xy[:, None, :] - line_xy[:-1], vectors), squared,
        out=np.zeros((len(route_xy), len(vectors))), where=squared > 1e-12,
    )
    projections = line_xy[:-1] + np.clip(fractions, 0., 1.)[..., None] * vectors
    return np.sqrt(np.min(np.sum((route_xy[:, None, :] - projections) ** 2, axis=-1), axis=1))


def match_approach(view: Any, *, target_kind: str = "stop_sign", near_m: float = 5.0,
                   approach_m: float = 60.0, min_approach_m: float = 0.0,
                   hold_steps: int = 20) -> Selection | None:
    """Lightweight geometric match: does the ego route approach a ``target_kind`` stop line?

    Returns the sequence window (``start``, ``stop`` frame positions) of the nearest such approach,
    or ``None``. No attack labels, no stop/facing/history gates.
    """
    scenario_map = view.scenario_map()
    if isinstance(scenario_map, Unavailable):
        return None
    frames = tuple(view.frames)
    states = [view.frame_data(frame).ego for frame in frames]
    if len(frames) < 2 or any(state is None for state in states):
        return None
    route = np.stack([np.asarray(state.pose, dtype=float)[:2, 3] for state in states])
    progress = np.r_[0., np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
    lines = sorted((l for l in scenario_map.stop_lines.values() if l.kind == target_kind),
                   key=lambda l: l.id)

    best: Selection | None = None
    for line in lines:
        distances = _line_distances(route, np.asarray(line.points, dtype=float)[:, :2])
        if float(distances.min()) > near_m:
            continue
        stop = int(np.argmin(distances))
        along = progress[stop] - progress
        starts = [i for i in range(stop + 1) if min_approach_m <= along[i] <= approach_m]
        first = starts[0] if starts else 0
        last = min(stop + hold_steps, len(frames) - 1)
        if last <= first:
            continue
        if best is None or first < best.start:
            best = Selection(view.scenario_id, frames[first].position, frames[last].position)
    return best


def filter_scenes(dataset: Any, simulator: Any, avstack: Any, *, seed: int = 0, timing: Any = None,
                  **match_params: Any) -> list[Selection]:
    """Scan every scene of ``dataset`` and return the matched sequences (scene + frame window)."""
    kwargs = {} if timing is None else {"timing": timing}
    cache = FrameDataCache()
    selections: list[Selection] = []
    for scenario in dataset.scenarios():
        with ClosedLoopServices(dataset, simulator, avstack, cache, **kwargs) as services:
            view = services.scenario(scenario.id, seed=seed)
            selection = match_approach(view, **match_params)
        if selection is not None:
            selections.append(selection)
    return selections


def write_selection(selections: list[Selection], out_path: Path, *, dataset_type: str) -> None:
    document = {
        "format": SELECTION_FORMAT, "version": SELECTION_VERSION, "dataset_type": dataset_type,
        "selections": [{"scenario_id": s.scenario_id, "start": s.start, "stop": s.stop}
                       for s in selections],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def _dataset_type(dataset: Any) -> str:
    return f"{type(dataset).__module__}:{type(dataset).__qualname__}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter a NuRec corpus into a scene/frame selection.")
    parser.add_argument("run_config", type=Path, help="A run config whose dataset is the NuRec corpus")
    parser.add_argument("--target-kind", default="stop_sign")
    parser.add_argument("--near-m", type=float, default=5.0)
    parser.add_argument("--approach-m", type=float, default=60.0)
    parser.add_argument("--min-approach-m", type=float, default=0.0)
    parser.add_argument("--hold-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True, help="Output selection JSON")
    args = parser.parse_args()

    from avsectester.experiment.config import load_configuration

    config = load_configuration(args.run_config)
    selections = filter_scenes(
        config.dataset, config.simulator, config.avstack, seed=args.seed,
        timing=config.runs.timing, target_kind=args.target_kind, near_m=args.near_m,
        approach_m=args.approach_m, min_approach_m=args.min_approach_m, hold_steps=args.hold_steps)
    write_selection(selections, args.out, dataset_type=_dataset_type(config.dataset))
    print(f"selected {len(selections)} sequences -> {args.out}")
    for selection in selections:
        print(f"  {selection.scenario_id}: [{selection.start}, {selection.stop}]")


if __name__ == "__main__":
    main()
