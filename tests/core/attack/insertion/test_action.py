"""Insertion actions expose evidence and own their world-object cleanup."""
from contextlib import ExitStack
from dataclasses import replace

import numpy as np
import pytest

from avsectester.attacks.insertion import InsertObject, Insertion, InsertionAttackAction, PlaneAsset
from avsectester.attacks.insertion.placement import Orientation, WorldPlacement
from avsectester.closed_loop.simulators.base import SensorView
from avsectester.data_types import ActorState
from tests.fakes import MemorySimulator


def test_insertion_attack_action(camera, optical_from_world):
    image = np.full((80, 100, 3), [20, 60, 80], np.uint8)
    texture = np.full((16, 16, 4), [220, 0, 0, 255], np.uint8)
    target = Insertion("target", PlaneAsset(texture, 4., 2.), WorldPlacement((10., 0., 0.)),
                       Orientation("fixed_world", (0., 0., 180.)))
    view = SensorView("front", image, camera, optical_from_world,
                      {"unbounded": ActorState(np.eye(4))}, ActorState(np.eye(4)), 0., 0)
    action = InsertionAttackAction("front", target, active_for_us=100000)
    assert action.active_for_us == 100000
    rendered = action.apply(image, view)
    assert np.any(rendered != image)
    assert action.receipt_details() == {
        "rendered": True, "reason": "", "occlusion_source": "actor_cuboids",
        "ignored_occluders": ("unbounded",),
    }
    action.apply(image, replace(view, depth=np.full((80, 100), np.inf)))
    assert action.receipt_details()["ignored_occluders"] == ()


def test_insert_object(make_object_in_front):
    with MemorySimulator().create_runtime() as simulator_runtime:
        simulator_runtime.reset()
        asset, world_from_object = make_object_in_front(simulator_runtime.sensor_view("front"))
        action = InsertObject("sign", asset, world_from_object)
        with ExitStack() as resources:
            action.apply(simulator_runtime, resources)
            assert simulator_runtime.state().objects["sign"].obstacle is True
            details = action.receipt_details()
            assert set(details) == {"object_id", "asset_category", "world_from_object", "velocity", "obstacle"}
            assert details["object_id"] == "sign" and details["asset_category"] == asset.category
            np.testing.assert_array_equal(details["world_from_object"], world_from_object)
            assert details["velocity"] == (0., 0., 0.) and details["obstacle"] is True
        assert simulator_runtime.state().objects == {}
        surface = InsertObject("surface", asset, world_from_object, obstacle=False)
        with ExitStack() as resources:
            surface.apply(simulator_runtime, resources)
            assert simulator_runtime.state().objects["surface"].obstacle is False
            assert surface.receipt_details()["obstacle"] is False
        with ExitStack() as resources:
            action.apply(simulator_runtime, resources)
            simulator_runtime.remove_object("sign")
            assert "sign" not in simulator_runtime.state().objects
        assert "sign" not in simulator_runtime.state().objects
        with pytest.raises(ValueError, match="velocity must contain three finite"):
            InsertObject("sign", asset, world_from_object, velocity=(0., np.nan, 0.))
        with pytest.raises(TypeError, match="obstacle must be a boolean"):
            InsertObject("sign", asset, world_from_object, obstacle="no")
