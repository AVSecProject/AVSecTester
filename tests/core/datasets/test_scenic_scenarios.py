"""Scenic centerlines join in travel order and use the mapped road elevation."""

from types import SimpleNamespace

import numpy as np
import pytest

from avsectester.datasets.implemented.carla.scenic_scenarios import lane_orientation, route_points
from avsectester.maps import Lane, ScenarioMap


def _scenic_lane(points):
    return SimpleNamespace(centerline=SimpleNamespace(points=points))


def _mapped_lane(name, centerline):
    points = np.asarray(centerline)
    offset = np.array([0., 1., 0.])
    return Lane(name, points, points + offset, points - offset)


def test_lane_orientation():
    positions = ((1., 2.), (3., 4.))
    orientations = (SimpleNamespace(yaw=0.), SimpleNamespace(yaw=0.5))
    lane = SimpleNamespace(orientation=dict(zip(positions, orientations)))

    assert lane_orientation(lane, positions[0]) is orientations[0]
    assert lane_orientation(lane, positions[1]) is orientations[1]


def test_route_points():
    lane = _mapped_lane("sloped", [[0., 0., 1.], [6., 0., 4.]])
    scenario = ScenarioMap(lanes={lane.id: lane})
    incoming = _scenic_lane(((0., 0.), (2., 0.), (3., 0.)))
    outgoing = _scenic_lane(((2.8, 0.), (3., 0.), (3., .2), (4., 0.), (6., 0.)))

    assert route_points(scenario, (incoming, outgoing)) == (
        (0., 0., 1.), (2., 0., 2.), (3., 0., 2.5), (4., 0., 3.), (6., 0., 4.),
    )

    lower = _mapped_lane("lower", [[0., 0., 0.], [10., 0., 0.]])
    upper = _mapped_lane("upper", [[0., 1., 2.], [10., 1., 2.]])
    ambiguous = ScenarioMap(lanes={lower.id: lower, upper.id: upper})
    scenic = _scenic_lane(((0., 0.), (10., 0.)))

    with pytest.raises(ValueError, match="Driving lane heights differ by more than 1 m"):
        route_points(ambiguous, (scenic,))
