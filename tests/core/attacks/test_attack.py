"""Public attack contracts and selected intervals."""

import numpy as np
import pytest

from avsectester.attacks import Attack, OfflineContext, OnlineContext
from avsectester.data_types import Unavailable


def test_save_and_load_artifacts(tmp_path):
    attack = Attack()
    artifacts = {"image": np.full((2, 3, 4), 120, np.uint8)}
    attack.save_artifacts(artifacts, tmp_path)
    restored = attack.load_artifacts(tmp_path)
    np.testing.assert_array_equal(restored["image"], artifacts["image"])


def test_default_phases(segment):
    attack = Attack()
    assert attack.run_offline(OfflineContext(None, (segment,))) is None
    assert attack.deployment_ticks(segment) == 0
    runtime = attack.create_runtime(segment, None, Unavailable("No map"))
    context = OnlineContext(0, "setup", 0., 0)
    assert runtime.setup(context) == () and runtime.step(context) == ()
    assert runtime.stop(context) is None


def test_configuration_parameters():
    class ConfiguredAttack(Attack):
        def __init__(self, count=2):
            self.count = count

    assert ConfiguredAttack().configuration_parameters() == {"count": 2}

    class VariadicAttack(Attack):
        def __init__(self, **options):
            pass

    class HiddenParameterAttack(Attack):
        def __init__(self, value=1):
            pass

    with pytest.raises(TypeError, match="variadic"):
        VariadicAttack().configuration_parameters()
    with pytest.raises(TypeError, match="no matching attribute"):
        HiddenParameterAttack().configuration_parameters()
