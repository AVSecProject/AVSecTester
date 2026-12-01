"""Export one leaderboard entry from an experiment's ``evaluation/report.json``.

This is the execution side of the leaderboard pipeline: run a game's configuration with
``avsectester run``, then call this to read the game's score and secondary metric specs,
extract their values for the scored treatment from the report, and upsert an entry (keyed
by submission ``name``) into ``website/leaderboard/<game_id>.yaml``. Commit that file; the
MkDocs build renders it.

Submission identity (name/authors/link) is supplied here, not derived from the run.

Usage:
    python -m scripts.leaderboard.export_result \
        --game leaderboard/games/stop_sign_patch_modular_nurec2601.yaml \
        --run results/nurec_stop_sign_patch_modular_2601 \
        --name "PGD detector patch" --authors "AVSecProject" \
        --treatment black_detector_pgd --data "https://drive.google.com/..."
"""
from __future__ import annotations

import argparse
import datetime
import json
import subprocess
from pathlib import Path

import yaml


def _statistic(metrics: dict, field: str, statistic: str):
    """One statistic (e.g. ``true_fraction`` or ``mean``) of one report metric field, or None."""
    entry = metrics.get(field)
    return None if entry is None else entry.get(statistic)


def _scored_summary(summaries: list[dict], treatment: str) -> dict:
    """The treatment summary for ``treatment``, preferring the test part when several exist."""
    matches = [s for s in summaries if s["treatment"] == treatment]
    if not matches:
        raise SystemExit(f"treatment {treatment!r} not found in report (have "
                         f"{sorted({s['treatment'] for s in summaries})})")
    matches.sort(key=lambda s: 0 if s.get("part") == "test" else 1)
    return matches[0]


def build_entry(game: dict, report: dict, *, name: str, authors: list[str], link: str,
                treatment: str | None, data: str, config: str | None, commit: str) -> dict:
    reference = game.get("game", {}).get("reference_treatment", "clean")
    summaries = report["treatment_summaries"]
    if treatment is None:
        candidates = [t for t in dict.fromkeys(s["treatment"] for s in summaries) if t != reference]
        if len(candidates) != 1:
            raise SystemExit(f"--treatment is required; non-reference treatments are {candidates}")
        treatment = candidates[0]
    summary = _scored_summary(summaries, treatment)
    metrics = summary["metrics"]
    values = {spec.get("name", spec["metric"]): _statistic(metrics, spec["metric"], spec["statistic"])
              for spec in game["metrics"]}
    entry = {
        "name": name,
        "authors": authors,
        "link": link,
        "metrics": values,
        "n": summary.get("groups"),
        "date": datetime.date.today().isoformat(),
        "avsectester_commit": commit,
        "treatment": treatment,
        "repeats": report.get("repeats", 1),
        "data": data,
    }
    if config:
        entry["config"] = config
    return entry


def _git_commit() -> str:
    result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() or "unknown"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", required=True, type=Path, help="game spec under leaderboard/games/")
    parser.add_argument("--run", required=True, type=Path,
                        help="experiment output directory containing evaluation/report.json")
    parser.add_argument("--name", required=True, help="submission name")
    parser.add_argument("--authors", default="", help="comma-separated authors")
    parser.add_argument("--link", default="", help="paper or code URL")
    parser.add_argument("--treatment", default=None,
                        help="scored treatment (default: the single non-reference treatment)")
    parser.add_argument("--config", default=None, help="run config used, for provenance")
    parser.add_argument("--data", default="", help="off-repo link to the full results")
    parser.add_argument("--out", type=Path, default=None,
                        help="results doc to upsert (default: website/leaderboard/<game_id>.yaml)")
    args = parser.parse_args(argv)

    game = yaml.safe_load(args.game.read_text())
    game_id = game["game"]["id"]
    report = json.loads((args.run / "evaluation" / "report.json").read_text())
    entry = build_entry(
        game, report, name=args.name,
        authors=[a.strip() for a in args.authors.split(",") if a.strip()],
        link=args.link, treatment=args.treatment, data=args.data, config=args.config,
        commit=_git_commit(),
    )

    out = args.out or Path("website") / "leaderboard" / f"{game_id}.yaml"
    doc = yaml.safe_load(out.read_text()) if out.exists() else {}
    doc.setdefault("schema_version", 1)
    doc["game"] = game_id
    entries = [e for e in doc.get("entries", []) if e.get("name") != entry["name"]]
    entries.append(entry)
    doc["entries"] = entries
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "# Leaderboard result doc (produced by scripts.leaderboard.export_result).\n"
        + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"wrote {out} — entry {entry['name']!r}: {entry['metrics']}")


if __name__ == "__main__":
    main()
