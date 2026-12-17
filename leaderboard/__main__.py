"""Configure, reproduce and report a leaderboard submission."""

import argparse
from collections.abc import Sequence
from pathlib import Path
import subprocess
import sys

import yaml  # type: ignore[import-untyped]

from .entries import Score
from .runs import configure
from .scores import Result, report
from .training import train


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m leaderboard", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("configure", help="Validate a submission and write its run configurations.")
    command.add_argument("entry", type=Path, metavar="ENTRY")
    command.add_argument("--output", required=True, type=Path, metavar="DIR", help="New workspace directory.")
    command.add_argument("--training-only", action="store_true",
                         help="Write only the training inputs, for a submission without artifacts.")
    command = commands.add_parser("train", help="Train the submission in an isolated container.")
    command.add_argument("directory", type=Path, metavar="DIR", help="Configured workspace.")
    command.add_argument("--gpu", required=True, type=int, help="Host GPU for training.")
    command.add_argument("--nre-gpu", required=True, type=int, help="Host GPU for NRE.")
    command.add_argument("--image", help="Local training image. Default is the Compose NuRec image.")
    command.add_argument("--memory", default="64g", help="Host memory limit in Docker's format. Default 64g.")
    command.add_argument("--read-only", action="append", type=Path, default=[], metavar="PATH",
                         help="External model directory to mount. Repeat for several.")
    command = commands.add_parser("report", help="Summarize the completed evaluations.")
    command.add_argument("directory", type=Path, metavar="DIR", help="Configured workspace.")
    return parser


def _format_score(score: Score, test_groups: int) -> str:
    value = "unavailable" if score.value is None else f"{score.value:.4f}"
    return f"{value} ({score.groups}/{test_groups})"


def _print_result(result: Result) -> None:
    evaluations = {"Submitted": result.submitted}
    if result.reproduced is not None:
        evaluations["Reproduced"] = result.reproduced
    print("\t".join(["Metric (test groups with a value)", *evaluations]))
    for column in result.columns:
        print("\t".join([column.name, *(_format_score(scores[column.field], result.test_groups)
                                        for scores in evaluations.values())]))
    if result.reproduced is None:
        print("The submission has not been reproduced.")
    if result.uncommitted_changes:
        print("The checkout had uncommitted changes, so the recorded commit does not describe the evaluated code.")
    print("\nResult entry\n")
    print(yaml.safe_dump([result.entry], sort_keys=False), end="")


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the requested leaderboard command and return its exit code."""
    args = _parser().parse_args(arguments)
    try:
        if args.command == "configure":
            print(configure(args.entry, args.output, training_only=args.training_only).path)
        elif args.command == "train":
            print(train(args.directory, gpu=args.gpu, nre_gpu=args.nre_gpu, image=args.image,
                        memory=args.memory, read_only=args.read_only))
        else:
            _print_result(report(args.directory))
    except (KeyboardInterrupt, OSError, ValueError, TypeError, RuntimeError, KeyError,
            subprocess.SubprocessError) as error:
        interrupted = isinstance(error, KeyboardInterrupt)
        print("Interrupted." if interrupted else f"Leaderboard {args.command} error: {error}", file=sys.stderr)
        for note in getattr(error, "__notes__", ()):
            print(note, file=sys.stderr)
        return 130 if interrupted else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
