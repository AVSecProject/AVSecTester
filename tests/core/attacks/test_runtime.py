"""Online-phase records validate subscriptions, actions and callback output access."""
import pytest

from avsectester.attacks import AVStackAttackAction, OnlineContext, ResultSubscription


def test_result_subscription():
    assert ResultSubscription("physical_state").kind == "physical_state"
    with pytest.raises(ValueError, match="Unknown attack result kind"):
        ResultSubscription("commands")


def test_avstack_attack_action():
    action = AVStackAttackAction("command", lambda value, context: value)
    assert action.apply(3, OnlineContext(0, "command", 0., 0)) == 3
    with pytest.raises(ValueError, match="nonempty"):
        AVStackAttackAction("", lambda value, context: value)
    with pytest.raises(TypeError, match="callable"):
        AVStackAttackAction("command", None)
