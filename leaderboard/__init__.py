"""Specifications and published entries for the attack leaderboard."""

from __future__ import annotations

from pathlib import Path

from .entries import Entry, load_entries
from .specification import Game, load_game


def load_leaderboard(root: str | Path) -> tuple[tuple[Game, tuple[Entry, ...]], ...]:
    """Read the paired game and results files in a leaderboard data directory."""
    root = Path(root)
    games = {path.parent.name: path for path in (root / "games").glob("*/game.yaml")}
    results = {path.stem: path for path in (root / "results").glob("*.yaml")}
    for game_id in sorted(games.keys() - results.keys()):
        expected = root / "results" / f"{game_id}.yaml"
        raise ValueError(f"Missing results file {expected} for game specification {games[game_id]}")
    for game_id in sorted(results.keys() - games.keys()):
        expected = root / "games" / game_id / "game.yaml"
        raise ValueError(
            f"Unexpected results file {results[game_id]}. Missing game specification {expected}"
        )
    pairs = []
    for game_id, path in sorted(games.items()):
        game = load_game(path)
        pairs.append((game, load_entries(results[game_id], game)))
    return tuple(pairs)


__all__ = ["load_leaderboard"]
