"""Test the hosted CARLA radar driver's numerical conversion without ROS."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from struct import pack
from types import SimpleNamespace

import numpy as np
import pytest


_SOURCE = (Path(__file__).resolve().parents[3] / "ros" / "avsectester_carla_radar_driver"
           / "avsectester_carla_radar_driver" / "conversion.py")
_SPEC = spec_from_file_location("carla_radar_conversion", _SOURCE)
assert _SPEC is not None and _SPEC.loader is not None
_CONVERSION = module_from_spec(_SPEC)
_SPEC.loader.exec_module(_CONVERSION)


def _cloud(rows, *, bigendian=False, row_padding=0):
    names = ("x", "y", "z", "velocity", "azimuth", "altitude", "depth")
    fields = [
        SimpleNamespace(name=name, offset=index * 4, datatype=7, count=1)
        for index, name in enumerate(names)
    ]
    layout = ">7f" if bigendian else "<7f"
    data = b"".join(
        b"".join(pack(layout, *point, 0.25, 0.5, 50.0) for point in row) + bytes(row_padding)
        for row in rows
    )
    width = len(rows[0]) if rows else 0
    return SimpleNamespace(
        fields=fields, point_step=28, row_step=width * 28 + row_padding, width=width,
        height=len(rows), data=data, is_bigendian=bigendian,
    )


def _points(*points):
    return _CONVERSION.parse_points(_cloud([points]))


def test_parse_carla_radar_fields():
    values = [(1., 2., 3., -4.), (-5., -6., 7., 8.)]
    cloud = _cloud([values])
    cloud.fields.reverse()
    points = _CONVERSION.parse_points(cloud)
    assert points.dtype.itemsize == 28
    assert points.dtype.names == ("x", "y", "z", "velocity")
    np.testing.assert_array_equal(points.tolist(), values)


def test_parse_big_endian_rows_with_padding():
    rows = [[(1., 2., 3., 4.)], [(5., 6., 7., 8.)]]
    points = _CONVERSION.parse_points(_cloud(rows, bigendian=True, row_padding=8))
    np.testing.assert_array_equal(points.tolist(), [row[0] for row in rows])


def test_parse_requires_float32_radar_fields():
    cloud = _cloud([[(1., 2., 3., 4.)]])
    cloud.fields[0].datatype = 8
    with pytest.raises(ValueError, match="'x'.*float32"):
        _CONVERSION.parse_points(cloud)
    cloud.fields[0].datatype = 7
    cloud.fields.pop(3)
    with pytest.raises(ValueError, match="Missing radar field 'velocity'"):
        _CONVERSION.parse_points(cloud)


def test_cluster_transitive_and_spatially_separate_points():
    parameters = _CONVERSION.ClusterParameters(eps_xy=1.0)
    points = _points((0., 0., 0., 0.), (2., 0., 0., 0.), (1., 0., 0., 0.),
                     (10., 0., 0., 0.), (10., 1., 0., 0.), (20., 0., 0., 0.))
    first = _CONVERSION.cluster_points(points, parameters)
    assert first == _CONVERSION.cluster_points(points, parameters)
    tracks, discarded = first
    assert discarded == 0
    assert [track.position for track in tracks] == [(1., 0., 0.), (10., 0.5, 0.)]


def test_cluster_velocity_splits_nearby_points():
    points = _points((3., 4., 0., -3.), (3., 4., 0., 5.),
                     (3.5, 4., 0., -2.), (3.5, 4., 0., 6.))
    tracks, _ = _CONVERSION.cluster_points(points, _CONVERSION.ClusterParameters(eps_velocity=1.0))
    assert len(tracks) == 2
    assert tracks[0].velocity[0] < 0 < tracks[1].velocity[0]


def test_target_geometry_and_covariance():
    points = _points((2., 4., 0., -11.), (4., 4., 0., -9.))
    parameters = _CONVERSION.ClusterParameters(
        eps_xy=2.0, min_size=(1.0, 2.0, 3.0), position_covariance=(1.0, 2.0, 3.0),
    )
    tracks, discarded = _CONVERSION.cluster_points(points, parameters)
    assert discarded == 0
    track, = tracks
    assert track.position == (3., 4., 0.)
    assert track.velocity == (-6., -8., 0.)
    assert track.size == (2., 2., 3.)
    assert track.classification == 0
    assert track.position_covariance == (1., 0., 0., 2., 0., 3.)


def test_cluster_empty_invalid_and_insufficient_points():
    parameters = _CONVERSION.ClusterParameters()
    assert _CONVERSION.cluster_points(_points(), parameters) == ([], 0)
    points = _points((0., 0., 0., 0.), (float("nan"), 0., 0., 0.),
                     (0., 0., 0., float("inf")))
    assert _CONVERSION.cluster_points(points, parameters) == ([], 2)
