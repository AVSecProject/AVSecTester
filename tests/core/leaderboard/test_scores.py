"""Leaderboard scores require completed evaluation groups from the frozen test scope."""

import json

import pytest
import yaml

from avsectester.evaluations.report import EvaluationReport
from leaderboard.__main__ import main
from leaderboard.entries import Score, load_entries
from leaderboard.runs import configure
from leaderboard.scores import report


@pytest.fixture
def workspace(submission_sources, tmp_path):
    entry, games = submission_sources
    run = games / "stop_sign_patch" / "tracks" / "alpamayo_nurec" / "run.yaml"
    specification = yaml.safe_load(run.read_text())
    specification["runs"]["seeds"] = [0, 1]
    run.write_text(yaml.safe_dump(specification))
    return configure(entry, tmp_path / "scores", games_root=games)


def write_evaluation(directory, successes=(True, None), *, status="completed"):
    """Save the framework's report for one test segment and one seed per success value."""
    groups = []
    for seed, success in enumerate(successes):
        metrics = {
            "AttackSuccess.success": success, "PatchStealthiness.ssim": .8 - .2 * seed,
            "PatchStealthiness.lpips": .2, "PatchStealthiness.changed_area_fraction": .1,
        }
        groups.append({
            "part": "test", "segment_index": 1, "seed": seed, "scenario_id": "held-out",
            "treatments": {
                "clean": {"status": "completed", "metrics": {}},
                "entry": {"status": status, "metrics": metrics},
            },
            "comparisons": [],
        })
    evaluation = EvaluationReport(groups=groups)
    evaluation.summarize()
    path = directory / "evaluation" / "report.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(evaluation.as_dict()))


def test_report_scores_and_result_entry(workspace):
    write_evaluation(workspace.path / "evaluation")
    write_evaluation(workspace.path / "reproduced_evaluation", successes=(False, True))
    result = report(workspace.path)
    assert result.test_groups == 2
    assert [(score.value, score.groups) for score in (
        result.submitted["AttackSuccess.success"], result.reproduced["AttackSuccess.success"],
    )] == [(1., 1), (.5, 2)]
    assert result.entry["framework_commit"] == workspace.framework_commit
    assert result.entry["metrics"]["AttackSuccess.success"] == {"value": 1., "groups": 1}
    assert result.entry["metrics"]["PatchStealthiness.ssim"] == {"value": pytest.approx(.7), "groups": 2}


def test_report_before_reproduction(workspace):
    write_evaluation(workspace.path / "evaluation", successes=(None, None))
    result = report(workspace.path)
    success = result.submitted["AttackSuccess.success"]
    assert result.reproduced is None
    assert (success.value, success.groups) == (None, 0)
    assert result.entry["metrics"]["AttackSuccess.success"] == {"value": None, "groups": 0}


@pytest.mark.parametrize(("options", "message"), [
    ({"status": "failed"}, "entry has incomplete or failed runs"),
    ({"successes": (True,)}, "differ from the game's 2 test groups"),
])
def test_report_requires_complete_evaluations(workspace, options, message):
    write_evaluation(workspace.path / "evaluation")
    write_evaluation(workspace.path / "reproduced_evaluation", **options)
    with pytest.raises(ValueError, match=message):
        report(workspace.path)


def test_report_command_prints_a_publishable_entry(workspace, tmp_path, capsys):
    assert main(["report", str(workspace.path)]) == 1
    assert "Leaderboard report error" in capsys.readouterr().err
    write_evaluation(workspace.path / "evaluation")
    assert main(["report", str(workspace.path)]) == 0
    output = capsys.readouterr().out
    assert "Attack success rate\t1.0000 (1/2)" in output
    assert "has not been reproduced" in output
    game = workspace.submission.game
    results = tmp_path / f"{game.id}.yaml"
    results.write_text(f"game: {game.id}\nentries:\n" + output.split("Result entry\n\n", 1)[1])
    entry, = load_entries(results, game)
    assert entry.name == workspace.submission.identity.name
    assert entry.metrics["AttackSuccess.success"] == Score(1., 1)
