"""Filter a NuRec corpus by a scenario's requirement: select the matching scenes and frames.

The scenario "an ego approaching a stop sign" has two realizations (see docs/development/scenic.md):
Scenic *constructs* it for CARLA, and here the attack's selector *finds* it in recordings. This
tool runs the attack's selection (``build_metadata`` --- ``select_stop_approach`` for the stop-sign
patch) over every scene of a NuRec dataset and writes the matches as an ``avsectester.metadata``
file of ``(scenario_id, start, stop)`` segments, consumed by a run through the ``metadata.load``
seam. The selection parameters live in the attack config, not in Scenic.

Selection is read-only: it needs the recorded ego route + map (NuRec's ``frame_data`` +
``scenario_map``), not a simulator rollout, so it runs without a CARLA server.

Usage (project env; the NuRec dataset must be present):
    python scripts/scenario/filter_nurec.py configs/runs/nurec_stop_sign_patch_modular_2601.yaml \
        --attack clean --seed 0 --out selected/nurec_stop_sign.metadata.json
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from avsectester.attack import AttackSegment
from avsectester.execution.frame_data_cache import FrameDataCache
from avsectester.execution.services import ClosedLoopServices
from avsectester.experiment.config import load_configuration
from avsectester.experiment.metadata_file import save_metadata


@dataclass(frozen=True)
class SceneResult:
    """The selector's outcome on one scene: its segments (empty => no match) and its reasons."""
    scenario_id: str
    segments: tuple[AttackSegment, ...]
    reasons: tuple[str, ...]

    @property
    def matched(self) -> bool:
        return bool(self.segments)


def filter_scenes(dataset: Any, simulator: Any, avstack: Any, attack: Any, *, seed: int = 0,
                  timing: Any = None) -> list[SceneResult]:
    """Run ``attack.build_metadata`` over every scene of ``dataset``; return per-scene results.

    Dataset-agnostic: it only drives the ``ScenarioView`` the selector reads, so it works on any
    dataset (NuRec recordings here). Each selected segment is validated against the attack.
    """
    kwargs = {} if timing is None else {"timing": timing}
    cache = FrameDataCache()
    results: list[SceneResult] = []
    for scenario in dataset.scenarios():
        with ClosedLoopServices(dataset, simulator, avstack, cache, **kwargs) as services:
            view = services.scenario(scenario.id, seed=seed)
            segments = tuple(attack.build_metadata(view))
            for segment in segments:
                attack.validate_segment(segment)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter a NuRec corpus by an attack's requirement.")
    parser.add_argument("run_config", type=Path, help="A run config whose dataset is the NuRec corpus")
    parser.add_argument("--attack", required=True, help="Attack name in the run config to select with")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True, help="Output avsectester.metadata JSON")
    args = parser.parse_args()

    config = load_configuration(args.run_config)
    if args.attack not in config.attacks:
        raise SystemExit(f"Attack {args.attack!r} not in the run config; have {sorted(config.attacks)}")
    attack = config.attacks[args.attack]

    results = filter_scenes(config.dataset, config.simulator, config.avstack, attack,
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
