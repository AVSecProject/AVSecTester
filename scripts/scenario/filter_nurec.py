"""Filter a NuRec corpus by a scenario's requirement: select the matching scenes and frames.

The standalone, scenario-owned selector for the NuRec line (the CARLA line selects by Scenic
construction). It runs the lightweight selector
:func:`avsectester.scenario.stop_sign_approach.select_approaches` over every scene of a
``NuRecDataset`` and writes the matches as an ``avsectester.metadata`` file of
``(scenario_id, start, stop)`` segments, consumed by a run through the ``metadata.load`` seam.
Selection never runs inside the attack.

The ``SelectionSpec`` comes from the Scenic scenario via ``scripts/scenario/scenic_select_spec.py``
(which reuses Scenic's parser); pass its JSON with ``--spec``, or rely on the defaults. Selection
is read-only (recorded ego route + map), so no CARLA server is needed.

Usage (project env; the NuRec dataset must be present):
    python scripts/scenario/filter_nurec.py configs/runs/nurec_stop_sign_patch_modular_2601.yaml \
        --spec selected/stop_sign.spec.json --seed 0 --out selected/nurec_stop_sign.metadata.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from avsectester.attack import AttackSegment
from avsectester.execution.frame_data_cache import FrameDataCache
from avsectester.execution.services import ClosedLoopServices
from avsectester.experiment.config import load_configuration
from avsectester.experiment.metadata_file import save_metadata
from avsectester.scenario.spec import SelectionSpec


@dataclass(frozen=True)
class SceneResult:
    """The selector's outcome on one scene: its segments (empty => no match) and its reasons."""
    scenario_id: str
    segments: tuple[AttackSegment, ...]
    reasons: tuple[str, ...]

    @property
    def matched(self) -> bool:
        return bool(self.segments)


def filter_scenes(dataset: Any, simulator: Any, avstack: Any, spec: SelectionSpec, *,
                  seed: int = 0, timing: Any = None) -> list[SceneResult]:
    """Run the scenario selector over every scene of ``dataset``; return per-scene results.

    Scenario- and dataset-agnostic: it resolves the scenario's own selector from ``spec`` and runs
    it over each scene's ``ScenarioView`` (map + ego route), so it works on NuRec recordings (and
    any other dataset) without a simulator rollout and without knowing the scenario.
    """
    selector = spec.resolve()
    kwargs = {} if timing is None else {"timing": timing}
    cache = FrameDataCache()
    results: list[SceneResult] = []
    for scenario in dataset.scenarios():
        with ClosedLoopServices(dataset, simulator, avstack, cache, **kwargs) as services:
            view = services.scenario(scenario.id, seed=seed)
            segments = tuple(selector(view, spec))
            results.append(SceneResult(scenario.id, segments, tuple(view.reasons)))
    return results


def _dataset_type(dataset: Any) -> str:
    return f"{type(dataset).__module__}:{type(dataset).__qualname__}"


def write_selection(results: Sequence[SceneResult], out_path: Path, *, dataset_type: str) -> int:
    """Write every matched segment to one ``avsectester.metadata`` file; return the segment count."""
    segments = tuple(segment for result in results for segment in result.segments)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_metadata(segments, out_path, dataset_type=dataset_type)
    return len(segments)


def _load_spec(path: Path | None) -> SelectionSpec:
    if path is None:
        return SelectionSpec()
    fields = {f.name for f in dataclasses.fields(SelectionSpec)}
    data = {k: v for k, v in json.loads(path.read_text()).items() if k in fields}
    return SelectionSpec(**data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter a NuRec corpus by a scenario's requirement.")
    parser.add_argument("run_config", type=Path, help="A run config whose dataset is the NuRec corpus")
    parser.add_argument("--spec", type=Path, default=None,
                        help="SelectionSpec JSON from scenic_select_spec.py (else defaults)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True, help="Output avsectester.metadata JSON")
    args = parser.parse_args()

    config = load_configuration(args.run_config)
    spec = _load_spec(args.spec)
    results = filter_scenes(config.dataset, config.simulator, config.avstack, spec,
                            seed=args.seed, timing=config.runs.timing)
    matched = [r for r in results if r.matched]
    count = write_selection(results, args.out, dataset_type=_dataset_type(config.dataset))

    print(f"scanned {len(results)} scenes; {len(matched)} matched; {count} segments -> {args.out}")
    for result in matched:
        windows = ", ".join(f"[{s.start.position}, {s.stop.position}]" for s in result.segments)
        print(f"  {result.scenario_id}: {windows}")
    if not matched:
        example = next((r for r in results if r.reasons), None)
        if example is not None:
            print(f"  no matches; e.g. {example.scenario_id}: {'; '.join(example.reasons)}")


if __name__ == "__main__":
    main()
