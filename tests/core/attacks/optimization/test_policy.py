"""Target trajectories and the access checks of the shared policy optimization."""
import numpy as np
import pytest

from avsectester.attacks.optimization.policy import policy_scoring, route_target
from avsectester.closed_loop.avstacks import DrivingAdapter, PolicyScoring
from tests.fakes import ConstantAVStack


def test_route_target():
    # The route turns left after 10 m. The ego is 4 m along it and faces along its first part.
    route = np.array([[0., 0., 0.], [10., 0., 0.], [10., 0.01, 0.], [10., 6., 0.]])
    pose = np.eye(4)
    pose[:3, 3] = 4., 1., 0.
    times = np.array([1., 3., 5.])
    np.testing.assert_allclose(route_target(route, pose, 2., times),
                               [[2., -1.], [6., -1.], [6., 3.]], atol=1e-6)
    accelerated = route_target(route, pose, 2., times, acceleration_mps2=1.)
    np.testing.assert_allclose(accelerated[0], [2.5, -1.])
    # The target continues straight past the end of the route: 10 + 12.5 m reach, 12 m are left.
    np.testing.assert_allclose(accelerated[2], [6., 15.5], atol=1e-6)


def test_route_target_rotated_ego():
    pose = np.eye(4)
    pose[:2, :2] = [[0., -1.], [1., 0.]]
    route = np.array([[0., 0., 0.], [0., 20., 0.]])
    np.testing.assert_allclose(route_target(route, pose, 5., np.array([1., 2.])),
                               [[5., 0.], [10., 0.]], atol=1e-9)


def test_policy_scoring_access():
    with pytest.raises(ValueError, match="binds policy_scoring"):
        policy_scoring(DrivingAdapter(lambda seed: ConstantAVStack()))
    with pytest.raises(ValueError, match="not bound"):
        DrivingAdapter(lambda seed: ConstantAVStack(), policy_scoring=PolicyScoring(
            ("front",), lambda observation, components: None, planned_positions_id="plans"))
