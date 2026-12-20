"""Vehicle insertion at a pose selected for the segment."""

import numpy as np
import pytest

from avsectester.attacks import OnlineContext
from avsectester.attacks.insertion import InsertObject
from avsectester.attacks.implemented.vehicle_insertion_attack import VehicleInsertionAttack
from avsectester.rendering import ExposureHarmonizer, MeshAsset, MeshPart
from avsectester.segments import ScenarioSegment, WorldPoseTarget
from tests.fakes import MemoryDataset


@pytest.fixture
def vehicle_asset():
    part = MeshPart(np.array([[0., -1., 0.], [0., 1., 0.], [0., 0., 2.]]), np.array([[0, 1, 2]]),
                    color=np.array([255] * 4, np.uint8))
    return MeshAsset((part,), (0., 2., 2.), "vehicle")



def test_create_runtime(vehicle_asset):
    dataset = MemoryDataset()
    start, _, stop, *_ = dataset.frames("scene")
    scenario_map = dataset.scenario_map("scene")
    placement = np.eye(4)
    placement[:3, 3] = [12., 2., 1.]
    segment = ScenarioSegment("scene", start, stop, WorldPoseTarget(placement))
    harmonizer = ExposureHarmonizer()
    attack = VehicleInsertionAttack(vehicle_asset, harmonizer=harmonizer)
    runtime = attack.create_runtime(segment, None, scenario_map)
    action, = runtime.setup(OnlineContext(0, "setup", 0., 0))
    assert isinstance(action, InsertObject) and action.object_id == "inserted_vehicle"
    assert action.asset is vehicle_asset and action.harmonizer is harmonizer
    np.testing.assert_array_equal(action.world_from_object, placement)
    with pytest.raises(ValueError, match="requires a WorldPoseTarget"):
        attack.create_runtime(ScenarioSegment("scene", start, stop), None, scenario_map)
