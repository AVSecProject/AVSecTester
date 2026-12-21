"""HTML renderers consume saved reports and public prepared experiment records."""
from copy import deepcopy
from dataclasses import replace
from html import unescape
import json
import re

import numpy as np
from PIL import Image

from avsectester.attacks import OfflineReport
from avsectester.closed_loop.avstacks import DrivingAdapter
from avsectester.evaluation import EvaluationReport
from avsectester.evaluation.implemented.general import StopImpact
from avsectester.experiment import Experiment, ExperimentConfiguration, RunsConfiguration
from avsectester.experiment.html_report import write_evaluation_html, write_offline_html
from avsectester.segments import SelectionRecord, load_segments
from tests.fakes import (
    ConstantAVStack, MemoryDataset, MemorySimulator, MinimalAttack, dataset_segments, write_test_segments,
)


def saved_preparation(directory, *, load=False):
    attack = MinimalAttack(assets={
        "optimizer": {"step_size": .0156862745}, "transforms": [{"type": "example:Nested"}],
    })
    dataset = MemoryDataset(decision_steps=10, scenario_ids=("training", "validation", "scene"))
    frames = dataset_segments(dataset, max_segments=4)
    segments = (
        replace(frames[0], part="train"), replace(frames[4], part="validation"),
        replace(frames[8], part="test"), replace(frames[11], part="test"),
    )
    if load:
        source = directory / "selected<signs>.json"
        write_test_segments(source, dataset, segments, selections=(
            SelectionRecord("training", "selected"),
            SelectionRecord("validation", "selected"),
            SelectionRecord("scene", "selected", ("<sign>",)),
        ))
        segments = load_segments(source)
    return Experiment.prepare(ExperimentConfiguration(
        dataset, MemorySimulator(), DrivingAdapter(lambda seed: ConstantAVStack()),
        {"attack": attack, "empty": MinimalAttack()}, segments=segments,
        runs=RunsConfiguration(seeds=(2,), output=directory),
    ))


def check_links(path):
    text = path.read_text()
    for target in re.findall(r'(?:href|src)="([^"]+)"', text):
        if target.startswith("#"):
            assert f'id="{target[1:]}"' in text
        else:
            assert not target.startswith(("http:", "https:", "data:"))
            assert (path.parent / target).exists()


def without_time(text):
    return re.sub(r"<time.*?</time>", "<time></time>", text)


def test_write_offline_html(tmp_path):
    saved_preparation(tmp_path)
    offline = OfflineReport(None)
    offline.status = "failed"
    offline.set_value("confidence", .12345678, unit="ratio (0–1)", description="Mean confidence.")
    offline.set_value("description", "<script>not executable</script>")
    offline.set_series("objective", [.7654321, .2345678], y_unit="ratio (0–1)",
                       description="Confidence before each update.")
    offline.set_image("texture", np.full((3, 4, 4), 255, dtype=np.uint8),
                      description="Replica face with the initial patch.")
    offline.set_table("samples", [{"frame": 1, "score": .7123456}, {"frame": 2, "score": .6123456}],
                      description="Captured samples.",
                      columns={"frame": "Recorded frame index.", "score": "Detector confidence (ratio)."})
    offline.set_table("wide", [{f"column_{i}": i for i in range(9)}])
    offline.set_table("large", [{"row": index, "marker": "not-inlined"} for index in range(51)])
    offline.save(tmp_path / "attacks" / "attack" / "offline_report")
    EvaluationReport().save(tmp_path / "evaluation")
    write_evaluation_html(tmp_path)
    path = write_offline_html(tmp_path)
    assert path == tmp_path.resolve() / "offline_report.html"
    text = path.read_text()
    assert "Offline report —" in text and "no offline output" in text
    assert "The offline phase failed. Values below are partial." in text
    assert "Mean confidence." in text and "ratio (0–1)" in text
    assert "Captured samples." in text and "Detector confidence (ratio)." in text
    assert "Replica face with the initial patch." in text
    visible = unescape(re.sub(r"<[^>]*>", "", text))
    assert "example:Nested" not in visible
    assert "0.1235" in text and "0.7123" in text and "0.0157" in text
    assert "&lt;script&gt;" in text and "<script>" not in text
    assert "<h4>samples — 2 rows</h4>" in text
    assert "<details><summary>large — 51 rows</summary>" in text
    assert "<details><summary>wide — 1 row</summary>" in text
    assert "not-inlined" in text
    assert '<th>type</th>' in text.lower()
    assert re.search(r'title="tests.fakes:MinimalAttack"[^>]*>MinimalAttack<', text)
    check_links(path)
    path.unlink()
    assert without_time(write_offline_html(tmp_path).read_text()) == without_time(text)


def test_write_evaluation_html(tmp_path):
    saved_preparation(tmp_path)
    label = "example.metrics:ExampleMetric"
    speed, stopped = f"{label}.speed", f"{label}.stopped"
    missing = f"{label}.missing"
    integer, zero = (f"{label}.{name}" for name in ("count", "zero"))
    impact = "StopImpact.a_to_b.reference_drove"
    report = EvaluationReport(groups=[{
        "part": "test", "segment_index": 3, "seed": 2, "scenario_id": "scene",
        "treatment_attacks": {"clean": None, "attack": "attack"},
        "treatments": {
            "clean": {"status": "completed", "error": None,
                      "metrics": {speed: 3.123456, stopped: False,
                                  integer: 7, zero: -1e-6}, "reasons": {}},
            "attack": {"status": "completed", "error": None,
                       "metrics": {speed: .901234, stopped: True, missing: None},
                       "metric_types": {missing: "number"},
                       "reasons": {missing: "no evidence"}},
        },
        "comparisons": [{"treatment_a": "clean", "treatment_b": "attack", "status": "completed",
                         "deltas": {speed: -2.222222, stopped: 1.}, "metrics": {impact: True}}],
    }], notes=["A saved note"], selections=[
        {"scenario_id": "scene", "status": "selected", "reasons": ["<sign>"]}],
        metrics=[{
            "type": "example.metrics:ExampleMetric", "label": label, "kind": "run",
            "summary": "Example physical measurements.", "options": {"threshold": .1234567},
            "fields": {
                "speed": {"description": "Physical speed after a decision.", "unit": "m/s"},
                "stopped": {"description": "The ego stopped.", "unit": None},
                "count": {"description": "Whole-number count.", "unit": None},
                "zero": {"description": "Signed zero.", "unit": None},
            },
        }, {
            "type": "avsectester.evaluation.implemented.general:StopImpact", "label": "StopImpact", "kind": "pair",
            "summary": StopImpact().describe().summary,
            "fields": {name: {"description": field.description, "unit": field.unit}
                       for name, field in StopImpact().describe().fields.items()},
        }], experiment={
            "dataset_type": "example:Dataset", "scenarios_considered": 1,
            "simulator_type": "example:Simulator", "avstack_type": "example:AVStack",
            "seeds": [2], "decision_steps": None, "executed_parts": ["test"],
            "comparison_groups": 1,
            "treatments": [{"treatment": "clean", "attack": None},
                           {"treatment": "attack", "attack": "attack"}],
        })
    report.record_error("Example", RuntimeError("a saved error"))
    report.summarize()
    evaluation = tmp_path / "evaluation"
    report.save(evaluation)
    plots = evaluation / "plots"
    plots.mkdir()
    Image.fromarray(np.zeros((3, 4, 3), np.uint8)).save(plots / "segment-00003-seed-2.png")

    path = write_evaluation_html(tmp_path)
    assert path == tmp_path.resolve() / "evaluation_report.html"
    text = path.read_text()
    assert "Evaluation report —" in text and "Part: test" in text and label in text
    results = re.search(r'<section id="results">(.*?)</section>', text, re.S).group(1)
    assert "<th>measurement</th><th>unit</th><th>clean</th><th>attack</th>" in results
    assert "3.1235<small>n = 1</small>" in results and "±" not in results
    assert "1 of 1 groups" in text and "—" in text
    differences = re.findall(
        r"<details( open)?><summary>Differences from ([^<]+)</summary>(.*?)</details>", text, re.S)
    assert differences[0][0] == " open" and differences[0][1] == "clean"
    assert "-2.2222<small>n = 1</small>" in differences[0][2]
    assert differences[1][1] == "attack"
    assert "-2.2222" not in differences[1][2]
    assert "2.2222<small>n = 1</small>" in differences[1][2]
    assert 'id="def-StopImpact-a_to_b.reference_drove"' in text
    assert '<summary><span title="avsectester.evaluation.implemented.general:StopImpact">StopImpact</span></summary>' in text
    assert "a saved error" in text
    details = re.search(r'<section id="group-details">(.*?)</section>', text, re.S).group(1)
    assert "<tbody><tr><td>status</td>" in details
    speed_link = ('<a href="#def-example.metrics:ExampleMetric-speed" '
                  'title="Physical speed after a decision.">speed</a>')
    assert speed_link in results
    assert re.search(r">stopped</a></td><td>—</td><td>no</td><td>yes</td>", details)
    assert re.search(r">count</a></td><td>—</td><td>7</td>", details)
    assert re.search(r">zero</a></td><td>—</td><td>0.0000</td>", details)
    assert "-0.0000" not in details
    assert "Physical speed after a decision." in text and "m/s" in text
    assert "frames 6–8" in text and "no evidence" in text and 'class="footnotes"' in text
    assert all(heading in text for heading in (
        "Experiment setup", "Run status", "Metric definitions", "Selection", "Errors and notes"))
    assert all(f'id="{identifier}"' in text for identifier in (
        "experiment-setup", "run-status", "metric-definitions", "results",
        "paired-differences", "group-details", "selection", "errors-and-notes"))
    visible = unescape(re.sub(r"<[^>]*>", "", text))
    assert "example:Dataset" not in visible and label not in visible
    assert '<span title="example:Dataset">Dataset</span>' in text
    assert 'class="metric-group"' in text and '<sup><a href="#reason-3-2-' in text
    assert "No description provided" in text and "full segment" in text
    check_links(path)
    path.unlink()
    assert without_time(write_evaluation_html(tmp_path).read_text()) == without_time(text)
    assert "hosted driving system" not in text
    manifest_path = tmp_path / "prepared.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["configuration"]["simulator"]["external_driving_system"] = {
        "type": "AutowareDrivingSystem",
    }
    manifest_path.write_text(json.dumps(manifest))
    hosted_report = write_evaluation_html(tmp_path).read_text()
    assert (">hosted driving system</td><td>"
            '<span title="AutowareDrivingSystem">AutowareDrivingSystem</span>') in hosted_report

    selection = re.search(r'<section id="selection">(.*?)</section>', text, re.S).group(1)
    assert "<th>scenario</th>" in selection and "<th>status</th>" in selection
    assert "<td>selected</td>" in selection
    assert "<summary>Scenarios: " in selection
    assert "&lt;sign&gt;" in selection and "<sign>" not in selection

    loaded = tmp_path / "loaded"
    saved_preparation(loaded, load=True)
    EvaluationReport().save(loaded / "evaluation")
    loaded_text = write_evaluation_html(loaded).read_text()
    assert f"Loaded 4 segments from {loaded.resolve()}/selected&lt;signs&gt;.json." in loaded_text
    assert "&lt;sign&gt;" in loaded_text

    report.repeats = 2
    first = report.groups[0]
    first["repeat"] = 0
    second = deepcopy(first)
    second["repeat"] = 1
    second["treatments"]["clean"]["metrics"][speed] = 5.123456
    second["treatments"]["attack"].update(status="failed", metrics={}, error="lost camera")
    second["comparisons"][0].update(status="failed", deltas={}, metrics={})
    report.groups.append(second)
    report.repeat_pairs = [{
        "part": "test", "segment_index": 3, "scenario_id": "scene", "seed": 2,
        "treatment": "clean", "repeat_a": 0, "repeat_b": 1, "metrics": {impact: True},
        "reasons": {}, "metric_types": {impact: "boolean"},
    }]
    report.record_error("StopImpact", RuntimeError("repeat-pair error"),
                        part="test", segment_index=3, seed=2, treatment="clean",
                        repeat_a=0, repeat_b=1)
    report.summarize()
    report.save(evaluation)
    for repeat in (0, 1):
        Image.fromarray(np.zeros((3, 4, 3), np.uint8)).save(
            plots / f"segment-00003-seed-2-repeat-{repeat}.png")
    text = write_evaluation_html(tmp_path).read_text()
    assert "<td>repeats</td><td>2</td>" in text
    assert "<th>seed</th><th>repeat</th><th>error</th>" in text
    assert "<td>attack</td><td>3</td><td>2</td><td>1</td><td>lost camera</td>" in text
    assert "<th>clean vs attack</th><th>clean vs clean (between repeats)</th>" in text
    assert "Differences between treatment means" in text
    assert "<td>-3.2222</td>" in text and "<td>3.2222</td>" in text
    assert "<th>treatment</th><th>repeat</th><th>repeat A</th><th>repeat B</th>" in text
    assert ("<td>RuntimeError: repeat-pair error</td><td>test</td><td>3</td><td>2</td>"
            "<td>clean</td><td>—</td><td>0</td><td>1</td>") in text
    assert 'href="evaluation/repeat_pair.csv"' in text
    for repeat in (0, 1):
        assert f"Segment 3 · seed 2 · repeat {repeat} · scene" in text
        assert f'src="evaluation/plots/segment-00003-seed-2-repeat-{repeat}.png"' in text
        assert f'<sup><a href="#reason-3-2-repeat-{repeat}-' in text
    identifiers = re.findall(r' id="([^"]+)"', text)
    assert len(identifiers) == len(set(identifiers))
    check_links(path)
