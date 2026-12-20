"""Render recorded camera frames as a GIF and filmstrip for each completed run."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from avsectester.evaluations.visualization import model_output_view, save_sequence
from avsectester.logging_config import configure_logging
from avsectester.runlog import RunLog

if TYPE_CHECKING:
    from avsectester.experiment import ExperimentResult

logger = logging.getLogger("avsectester.visualize")


def animate_runs(
    result: ExperimentResult, output_directory: str | Path, *, fps: int = 5,
) -> tuple[Path, ...]:
    """Group renderable runs by treatment under ``output_directory``."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    destination = Path(output_directory)
    logger.info("animating up to %d run(s) into %s", len(result.runs), destination)
    paths: list[Path] = []
    for run in result.runs:
        if run.log is None or run.log.status != "completed" or run.log.path is None:
            continue
        part = f"_{run.part}" if run.part is not None else ""
        name = f"segment-{run.segment_index:05d}_seed-{run.seed}_repeat-{run.repeat}{part}"
        log = RunLog.read(run.log.path)
        if not log.steps:
            logger.info("skip %s: no renderable camera frames recorded", name)
            continue
        made = save_sequence(
            log, destination / run.treatment, name=name, fps=fps, visualize=model_output_view,
        )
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
    logger.info("loading saved run logs from %s", source)
    result = ExperimentResult.load(source, configuration)
    destination = arguments.output or source / "run_animations"
    paths = animate_runs(result, destination, fps=arguments.fps)
    logger.info("done: wrote %d file(s) into %s", len(paths), destination)


if __name__ == "__main__":
    main()
