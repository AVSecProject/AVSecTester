"""LiDAR spoofing on a synthetic scan of a flat road."""
from __future__ import annotations

import numpy as np
import pytest

from avsectester.attacks import OnlineContext
from avsectester.attacks.implemented.lidar_spoofing_attack import LidarSpoofingAttack
from avsectester.attacks.implemented.lidar_spoofing_attack.spoofs import (
    SpooferReach, VehicleInjection, VehicleRemoval,
)
from avsectester.attacks.insertion.placement import AttachedPlacement, InsertionTarget, WorldPlacement
from avsectester.closed_loop.simulators.base import SensorView
from avsectester.data_types import ActorState, RosMessage, Unavailable
from avsectester.rendering import MeshAsset, MeshPart
from avsectester.segments import ScenarioSegment
from tests.fakes import MemoryDataset

pytest.importorskip("embreex")

HEIGHT = 2.
POINT = np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4"), ("channel", "u2"), ("distance", "f4")])


def road_scan() -> np.ndarray:
    elevation, azimuth = np.meshgrid(np.radians(np.linspace(-2, -20, 10)),
                                     np.radians(np.arange(-180, 180)), indexing="ij")
    distance = HEIGHT / np.sin(-elevation)
    points = np.zeros(elevation.shape, POINT)
    points["x"] = distance * np.cos(elevation) * np.cos(azimuth)
    points["y"] = distance * np.cos(elevation) * np.sin(azimuth)
    points["z"], points["distance"] = -HEIGHT, distance
    points["channel"] = np.arange(10)[:, None]
    return points.ravel()


def box_asset(length: float, width: float, height: float) -> MeshAsset:
    corners = np.array([[x, y, z] for x in (-length / 2, length / 2)
                        for y in (-width / 2, width / 2) for z in (0., height)])
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [1, 5, 7], [1, 7, 3], [0, 2, 6], [0, 6, 4]])
    part = MeshPart(corners, faces, color=np.array([200, 0, 0, 255], dtype=np.uint8))
    return MeshAsset((part,), (length, width, height), "vehicle")


def spoofed(attack: LidarSpoofingAttack, placement: AttachedPlacement | WorldPlacement,
            actors: dict[str, ActorState]) -> np.ndarray:
    frames = MemoryDataset().frames("scene")
    segment = ScenarioSegment("scene", frames[0], frames[2], target=InsertionTarget(placement))
    runtime = attack.create_runtime(segment, None, Unavailable("No map"))
    action, = runtime.step(OnlineContext(0, "step", 0., 0))
    assert runtime.step(OnlineContext(1, "step", .1, 1)) == ()
    sensor_from_world = np.eye(4)
    sensor_from_world[2, 3] = -HEIGHT
    message = RosMessage("sensor_msgs/msg/PointCloud2", {"data": road_scan()})
    view = SensorView("lidar_top", message, None, None, actors, ActorState(np.eye(4)), 0., 0,
                      sensor_from_world=sensor_from_world)
    return action.apply(message, view).fields["data"]


EVERYWHERE = SpooferReach((10.,), (45.,), (1.,), 50.)


def test_injection_replaces_the_returns_of_its_beams() -> None:
    spoof = VehicleInjection(box_asset(4., 2., 1.6), point_error_m=0., scan_error_m=0., reach=EVERYWHERE)
    placement = WorldPlacement((12., 0., 0.))
    points = spoofed(LidarSpoofingAttack(spoof), placement, {})
    added = points[points["z"] > -HEIGHT + 1e-3]
    # The sensor sees the rear face at 10 m and, from above, the roof behind it.
    assert np.isclose(added["x"].min(), 10.) and added["x"].max() <= 14.
    assert np.abs(added["y"]).max() <= 1.
    assert np.allclose(added["distance"], np.sqrt(added["x"]**2 + added["y"]**2 + added["z"]**2))
    shadow = (np.abs(np.arctan2(points["y"], points["x"])) < .05) & (points["x"] > 14.)
    assert not shadow.any()
    # Each firing returns one point, so the added points replace the road behind the vehicle.
    assert len(points) == len(road_scan())


def test_injection_is_limited_by_the_reach_of_the_spoofer() -> None:
    asset = box_asset(4., 2., 1.6)
    points = spoofed(LidarSpoofingAttack(VehicleInjection(asset)), WorldPlacement((8., 0., 0.)), {})
    added = points[points["z"] > -HEIGHT + .3]
    # A moving spoofer covers about 5 degrees at this distance, while the vehicle spans about 19.
    assert len(added) and np.degrees(np.abs(np.arctan2(added["y"], added["x"]))).max() < 3.
    far = spoofed(LidarSpoofingAttack(VehicleInjection(asset)), WorldPlacement((80., 0., 0.)), {})
    assert np.array_equal(far, road_scan())


def test_removal_clears_or_scatters_the_window_around_a_vehicle() -> None:
    pose = np.eye(4)
    pose[:3, 3] = (0., 15., 0.)
    actors = {"npc:0": ActorState(pose, extent=(4., 2., 1.6))}
    synchronized = VehicleRemoval(pulse_frequency_hz=None, elevation_width_deg=90., reach=EVERYWHERE)
    points = spoofed(LidarSpoofingAttack(synchronized), AttachedPlacement("npc:0"), actors)
    azimuth = np.degrees(np.arctan2(points["y"], points["x"]))
    assert np.abs(azimuth - 90.).min() > 22.5
    assert len(points) == len(road_scan()) * (360 - 45) // 360
    scattered = spoofed(LidarSpoofingAttack(VehicleRemoval(elevation_width_deg=90., reach=EVERYWHERE)),
                        AttachedPlacement("npc:0"), actors)
    # A pulse interval of 1 us spans 150 m, of which the sensor reports the first 100 m.
    share = (len(scattered) - len(points)) / (len(road_scan()) - len(points))
    assert .55 < share < .78
    with pytest.raises(ValueError, match="AttachedPlacement"):
        spoofed(LidarSpoofingAttack(synchronized), WorldPlacement((12., 0., 0.)), actors)
