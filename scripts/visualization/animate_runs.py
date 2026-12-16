"""Animate each saved closed-loop run into a GIF + filmstrip (any attack, any backend).

General visualization: reads the saved ``RunLog`` records under a run config's ``runs.output``
and renders the recorded camera frames of every run -- one per treatment and segment -- so the
treatments (for example a ``clean`` baseline and an attacked run) can be compared side by side.
It consumes only saved evidence (no model, no simulator) and makes no assumption about the attack
or the simulator, so it applies to every experiment rather than one demo.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from avsectester.evaluation.visualization import model_output_view, save_sequence
from avsectester.logging_config import configure_logging
from avsectester.runlog import RunLog

if TYPE_CHECKING:
    from avsectester.experiment import ExperimentResult

logger = logging.getLogger("avsectester.visualize")


def animate_runs(
    result: ExperimentResult, output_directory: str | Path, *, fps: int = 5,
) -> tuple[Path, ...]:
    """Write one GIF + filmstrip per completed run that has renderable camera frames.

    ``ExperimentResult.load`` reads logs without sensor payloads (evaluation needs only poses
    and metrics), so each run is re-read from its own directory with the recorded camera frames
    before rendering. Runs with no retained camera payloads yield nothing rather than an error.
    """
    destination = Path(output_directory)
    destination.mkdir(parents=True, exist_ok=True)
    logger.info("animating up to %d run(s) into %s", len(result.runs), destination)
    paths: list[Path] = []
    for run in result.runs:
        if run.log is None or run.log.status != "completed" or run.log.path is None:
            continue
        part = f"_{run.part}" if run.part is not None else ""
        name = f"{run.treatment}_segment-{run.segment_index:05d}_seed-{run.seed}{part}"
        log = RunLog.read(run.log.path)  # re-read WITH sensor data; the loaded log drops it
        if not log.steps:
            logger.info("skip %s: no renderable camera frames recorded", name)
            continue
        made = save_sequence(log, destination, name=name, fps=fps, visualize=model_output_view)
        if made:
            logger.info("wrote %s", Path(made[-1]).name)
            paths.extend(Path(item) for item in made)
    return tuple(paths)


def main() -> None:
    """Load CONFIG and animate its saved runs without model inference."""
    from avsectester.experiment import ExperimentResult, load_configuration

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configuration", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fps", type=int, default=5)
    arguments = parser.parse_args()
    configure_logging()
    configuration = load_configuration(arguments.configuration)
    source = Path(configuration.runs.output)
    logger.info("loading saved run logs from %s ...", source)
    result = ExperimentResult.load(source, configuration)
    destination = arguments.output or source / "run_animations"
    paths = animate_runs(result, destination, fps=arguments.fps)
    logger.info("done: wrote %d file(s) into %s", len(paths), destination)


if __name__ == "__main__":
    main()
