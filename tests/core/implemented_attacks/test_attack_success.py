"""AttackSuccess fails every group where the reference treatment does not stop before the line."""
from dataclasses import replace

import numpy as np
import pytest

from avsectester.evaluations import ComparisonGroup, UnavailableMetricValue
from avsectester.attacks.implemented.stop_sign_patch_attack.metrics import AttackSuccess
from avsectester.maps import StopLine
from avsectester.segments import StopSignTarget
from tests.fakes import stop_approach_map


def test_reference_and_failed_attacks(segment, make_log):
    line = StopLine("line", np.array([[5., -1., 0.], [5., 1., 0.]]), "stop", "stop_sign")
    scenario_map = replace(stop_approach_map(), stop_lines={line.id: line})

    def group(runs):
        target = StopSignTarget("sign", line.id, segment.start.position, 5.)
        return ComparisonGroup(replace(segment, target=target), 0, runs, scenario_map)

    stopping, running = make_log([4., 2., 0.]), make_log([4.] * 6)
    values = AttackSuccess().evaluate(group({"clean": stopping, "stopped": stopping, "ran": running}))
    assert values["ran"]["success"] is True and values["stopped"]["success"] is False
    assert isinstance(values["clean"]["success"], UnavailableMetricValue)
    # A reference run that crosses the line leaves no stop for the attack to suppress.
    failed = AttackSuccess().evaluate(group({"clean": running, "ran": running, "stopped": stopping}))
    assert failed["ran"]["success"] is False and failed["stopped"]["success"] is False
    other = AttackSuccess(reference_treatment="baseline").evaluate(group({"baseline": stopping, "ran": running}))
    assert other["ran"]["success"] is True
    with pytest.raises(ValueError, match="reference_treatment"):
        AttackSuccess(reference_treatment="")
