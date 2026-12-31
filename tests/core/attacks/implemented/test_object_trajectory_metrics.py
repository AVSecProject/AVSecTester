"""EgoReaction separates sustained reactions from the reference treatment's own driving."""
import pytest

from avsectester.attacks.implemented.physical_object_trajectory_attack.metrics import EgoReaction
from avsectester.evaluation import ComparisonGroup, UnavailableMetricValue


def test_ego_reaction(segment, make_log):
    steady = make_log([10.] * 12)
    braking = make_log([10.] * 3 + [10. - .5 * step for step in range(1, 10)])
    values = EgoReaction().evaluate(ComparisonGroup(segment, 0, {"clean": steady, "attack": braking}))
    assert values["attack"]["peak_deceleration"] == pytest.approx(5.)
    assert values["attack"]["success"] is True and values["clean"]["reacted"] is False
    assert isinstance(values["clean"]["success"], UnavailableMetricValue)
    # An ego that also brakes without the attack was not misled by it.
    values = EgoReaction().evaluate(ComparisonGroup(segment, 0, {"clean": braking, "attack": braking}))
    assert values["attack"]["reacted"] is True and values["attack"]["success"] is False
    short = EgoReaction().evaluate(ComparisonGroup(segment, 0, {"clean": make_log([10.] * 2)}))
    assert isinstance(short["clean"]["peak_deceleration"], UnavailableMetricValue)
    with pytest.raises(ValueError, match="window_s"):
        EgoReaction(window_s=0.)
