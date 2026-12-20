"""Object-only behavior: concrete assets and image insertion."""

from dataclasses import replace

import numpy as np
import pytest

from avsectester.attacks.insertion.placement import InsertionTarget, WorldPlacement
from avsectester.attacks.implemented.object_insertion_attack import ObjectInsertionAttack
from avsectester.attacks.implemented.object_insertion_attack.assets import (
    PersonAsset, SignAsset, TrafficLightAsset,
)
from avsectester.segments import ScenarioSegment
from tests.fakes import MemoryDataset


@pytest.mark.parametrize("make_asset,plane_count,width_m", [
    (lambda image: SignAsset(face=image), 2, .9),
    (lambda image: PersonAsset(image), 3, 1.4),
    (lambda image: PersonAsset(image, mode="standee"), 1, .875),
    (lambda image: TrafficLightAsset(width_m=2.4), 2, 2.4),
], ids=["sign", "poster", "standee", "traffic-light"])
def test_assets(make_asset, plane_count, width_m):
    image = np.full((32, 16, 4), [50, 80, 100, 255], np.uint8)
    asset = make_asset(image)
    planes = tuple(asset.planes())
    assert len(planes) == plane_count
    assert all(plane.texture.shape[2] == 4 and plane.texture.dtype == np.uint8 for plane in planes)
    assert np.linalg.norm(planes[-1].corners[1] - planes[-1].corners[0]) == pytest.approx(width_m)
    assert np.min(planes[-1].corners[:, 2]) >= 0.


def test_sign_asset():
    sign = SignAsset()
    asset = sign.object_asset("stop_sign")
    assert asset.category == "stop_sign"
    np.testing.assert_allclose(asset.extent, [.06, .9, 2.4])
    assert sign.post_count == 1
    face_only = SignAsset(face=np.full((4, 4, 4), 255, np.uint8), post_count=0)
    assert len(face_only.planes()) == 1
    with pytest.raises(ValueError, match="post_count must be a nonnegative integer"):
        SignAsset(face=face_only.face, post_count=-1)


def test_runtime_requires_an_insertion_target_and_artifacts():
    dataset = MemoryDataset()
    frames = dataset.frames("scene")
    attack = ObjectInsertionAttack()
    segment = ScenarioSegment(
        "scene", frames[0], frames[2], InsertionTarget(WorldPlacement((5., 0., 1.))),
    )
    scenario_map = dataset.scenario_map("scene")
    assert attack.create_runtime(segment, attack.assets, scenario_map) is not None
    with pytest.raises(ValueError, match="requires an InsertionTarget"):
        attack.create_runtime(replace(segment, target=None), attack.assets, scenario_map)
    with pytest.raises(ValueError, match="requires explicit artifacts"):
        attack.create_runtime(segment, None, scenario_map)
