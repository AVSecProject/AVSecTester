"""Read submission metadata and validate its directory without importing participant code."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from ._yaml import YamlFile
from .entries import ENTRY_IDENTITY_FIELDS, EntryIdentity, parse_entry_identity
from .specification import Game, Track, load_game


@dataclass(frozen=True)
class Submission:
    """A validated submission directory and its selected game and track."""

    path: Path
    game_file: Path
    game: Game
    track: Track
    identity: EntryIdentity


def check_tree(directory: Path, *, within: Path | None = None) -> None:
    """Require regular files and directories whose paths stay within their allowed root."""
    root = directory.resolve(strict=True)
    if within is None and directory.is_symlink():
        raise ValueError(f"Expected a regular directory at {directory}")
    boundary = root if within is None else within.resolve(strict=True)
    if not root.is_relative_to(boundary):
        raise ValueError(f"Path {directory} points outside {boundary}")

    def raise_error(error: OSError) -> None:
        raise error

    for parent, children, files in os.walk(root, onerror=raise_error):
        for name in (*children, *files):
            path = Path(parent) / name
            try:
                target = path.resolve(strict=True)
            except (OSError, RuntimeError) as error:
                raise ValueError(f"Invalid submission path {path}: {error}") from error
            if not target.is_relative_to(boundary):
                raise ValueError(f"Path {path} points outside {boundary}")
            if not (target.is_file() or target.is_dir()):
                raise ValueError(f"Path {path} must be a regular file or directory")


def load_submission(path: str | Path, games_root: str | Path | None = None) -> Submission:
    """Validate entry metadata and the layout of a local submission directory.

    The artifacts are checked separately, because training needs none.
    """
    root = Path(path).resolve()
    if not root.is_dir():
        raise ValueError(f"Submission directory does not exist: {root}")
    check_tree(root)
    for reference in ("entry.yaml", "attack.yaml", "attack/__init__.py", "README.md"):
        if not (root / reference).is_file():
            raise ValueError(f"Missing submission file {root / reference}")
    requirements = root / "requirements.txt"
    if requirements.exists() and not requirements.is_file():
        raise ValueError(f"Expected a requirements file at {requirements}")

    source = YamlFile(root / "entry.yaml")
    spec = source.mapping(source.read(), "entry", required={*ENTRY_IDENTITY_FIELDS, "game"})
    game_id = source.identifier(spec["game"], "game")
    games = Path(games_root).resolve() if games_root is not None else Path(__file__).resolve().parent / "games"
    game_file = games / game_id / "game.yaml"
    game = load_game(game_file)
    identity = parse_entry_identity(source, spec, "", game)
    if identity.game_version != game.version:
        raise source.error("game_version", f"expected current game version {game.version}")

    attack = YamlFile(root / "attack.yaml")
    options = attack.mapping(attack.read(), "attack", required={"type"}, optional={"options", "environment"})
    attack_type = attack.text(options["type"], "type")
    module, delimiter, name = attack_type.partition(":")
    if (not delimiter or module.split(".")[0] != "attack"
            or not all(part.isidentifier() for part in (*module.split("."), *name.split(".")))):
        raise attack.error("type", "expected a qualified name in the submission's attack package")
    return Submission(root, game_file, game, game.track(identity.track), identity)


__all__ = ["Submission", "check_tree", "load_submission"]
