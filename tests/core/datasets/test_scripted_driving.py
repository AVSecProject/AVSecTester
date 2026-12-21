"""Scripted conditions and actions consume canonical world and driving targets."""

import math

import pytest

from avsectester.data_types import WorldSnapshot
from avsectester.datasets.implemented.carla.scripted_driving import (
    AheadOfEgo, DrivingTarget, EgoNear, FollowRoute, Maneuver, ManeuverContext,
    ScriptedDriving, SetSpeed,
)
from tests.fakes import actor_state


_ROUTE = ((0., 0., 0.), (5., 0., 0.))


@pytest.fixture
def context():
    ego = actor_state((2., 3., 1.), yaw=math.pi / 2)
    npc = actor_state((2., 7., 1.))
    return ManeuverContext("npc:0", WorldSnapshot(3., 30, ego=ego, actors={"npc:0": npc}))


def test_ahead_of_ego(context):
    assert AheadOfEgo(4.).holds(context)
    assert not AheadOfEgo(4.1).holds(context)


def test_ego_near(context):
    assert EgoNear([2., 4.], 1.).holds(context)
    assert not EgoNear((2., 4.), .5).holds(context)


def test_follow_route(context):
    route = ((0., 1., 0.), (5., 1., 1.))
    target = DrivingTarget(_ROUTE, 8.)
    assert FollowRoute(route).apply(target, context) == DrivingTarget(route, 8.)
    assert target.route == _ROUTE


def test_set_speed(context):
    target = DrivingTarget(_ROUTE, 8.)
    assert SetSpeed(5.).apply(target, context) == DrivingTarget(_ROUTE, 5.)
    assert target.speed_mps == 8.


def test_maneuver_requires_actions():
    assert Maneuver(AheadOfEgo(7.), [SetSpeed(4.)]).then == (SetSpeed(4.),)
    with pytest.raises(ValueError, match="at least one ManeuverAction"):
        Maneuver(AheadOfEgo(7.), [])


def test_scripted_driving_normalizes_route_and_maneuvers():
    maneuver = Maneuver(AheadOfEgo(7.), (SetSpeed(4.),))
    driving = ScriptedDriving(list(_ROUTE), 8., maneuvers=[maneuver])
    assert driving.route == _ROUTE and driving.maneuvers == (maneuver,)
    with pytest.raises(ValueError, match="at least two finite XYZ"):
        ScriptedDriving(_ROUTE[:1], 8.)


def test_scripted_driving_rejects_incorrect_maneuver_types():
    with pytest.raises(TypeError, match="when requires a ManeuverCondition"):
        Maneuver(SetSpeed(4.), (SetSpeed(4.),))
    with pytest.raises(TypeError, match="then requires a sequence of ManeuverAction"):
        Maneuver(AheadOfEgo(7.), (AheadOfEgo(7.),))
    with pytest.raises(TypeError, match="maneuvers requires a sequence of Maneuver objects"):
        ScriptedDriving(_ROUTE, 8., maneuvers=(SetSpeed(4.),))
