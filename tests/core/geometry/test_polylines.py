"""Polyline projections keep the nearest point within the given segments."""

import numpy as np
import pytest

from avsectester.geometry.polylines import project_to_polyline


def test_project_to_polyline():
    points = np.array([[0., 0., 0.], [3., 0., 0.], [3., 4., 0.]])
    projected, index, distance = project_to_polyline(points, np.array([4., 2., 3.]))
    np.testing.assert_array_equal(projected, [3., 2., 0.])
    assert index == 1
    assert distance == pytest.approx(5.)

    projected, index, distance = project_to_polyline(points, np.array([3., 6., 0.]))
    np.testing.assert_array_equal(projected, points[-1])
    assert index == 1
    assert distance == pytest.approx(7.)
