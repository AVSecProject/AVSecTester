"""Pure-logic tests for the PlanFuzz insertion attack (no simulator required)."""
from __future__ import annotations

import numpy as np
import pytest

from avsectester.attack import AttackSegment
from avsectester.attack.insertion import InsertObject
from avsectester.datasets.base import FrameReference
from avsectester.rendering import GaussianAsset
from avsectester.implemented_attacks.object_insertion_attack import PlanFuzzInsertionAttack
from avsectester.implemented_attacks.object_insertion_attack.planfuzz import (
    DenialOfServiceOutcome, PlacementSearch, RoutePlacement, cardboard_box_asset,
    longest_low_run, object_clears_lane, planned_min_speed, planned_speed_profile, segment_key,
)


def _segment(scenario_id="scene", start=3, stop=8, route_kind="recorded"):
    start_ref = FrameReference(scenario_id, start, start, float(start))
    stop_ref = FrameReference(scenario_id, stop, stop, float(stop))
    return AttackSegment(scenario_id, start_ref, stop_ref, {"route_kind": route_kind})


def _command(speeds_mps):
    trajectory = [((0.0, 0.0, 0.0), None, 0)]
    for index, speed in enumerate(speeds_mps):
        previous = trajectory[-1][0]
        trajectory.append(((previous[0] + speed, 0.0, 0.0), None, (index + 1) * 1_000_000))
    return type("Command", (), {"trajectory": trajectory})()


def _step(speeds_mps=None, force_gt=False):
    command = None if speeds_mps is None else _command(speeds_mps)
    return type("Step", (), {"produced_command": command, "force_gt": force_gt})()


def test_cardboard_box_asset_extent_and_faces():
    box = cardboard_box_asset(0.6, 0.4, 0.5)
    assert box.extent == (0.6, 0.4, 0.5)
    assert len(box.surfaces) == 5  # four sides and a top
    with pytest.raises(ValueError):
        cardboard_box_asset(0.0, 0.4, 0.5)


def test_object_clears_lane_boundary():
    assert object_clears_lane(2.1, 0.2, 1.75) is True  # near edge at 1.9 >= 1.75
    assert object_clears_lane(-2.1, 0.2, 1.75) is True
    assert object_clears_lane(1.9, 0.2, 1.75) is False  # near edge at 1.7 < 1.75
    with pytest.raises(ValueError):
        object_clears_lane(float("inf"), 0.2, 1.75)


def test_route_placement_on_straight_route():
    poses = np.repeat(np.eye(4)[None], 12, axis=0).astype(float)
    poses[:, 0, 3] = np.arange(12) * 2.0  # ego travels along +X
    placement = RoutePlacement(poses, "none", None)
    pose = placement.pose(0, 10.0, 2.0)
    assert np.allclose(pose[:2, 3], [10.0, 2.0])  # 10 m ahead, 2 m to the left
    assert np.allclose(pose[:3, :3], np.eye(3))


def test_planned_speed_profile_and_low_run():
    assert planned_min_speed(_command([5.0, 4.0]).trajectory) == pytest.approx(4.0)
    steps = [_step([5.0]), _step([4.0]), _step([0.2]), _step(None), _step([9.0], force_gt=True)]
    assert planned_speed_profile(steps) == pytest.approx([5.0, 4.0, 0.2])
    assert longest_low_run([0.1, 0.2, 4.0, 0.3], 0.5) == 2
    with pytest.raises(ValueError):
        planned_speed_profile([_step(None), _step([2.0], force_gt=True)])


def test_denial_of_service_outcome():
    triggered = DenialOfServiceOutcome(4.0, 0.1, clean_stop_run=0, attacked_stop_run=5,
                                       stop_speed=0.5, min_slowdown=0.5, min_persistence_steps=3)
    assert triggered.triggered is True
    assert triggered.slowdown == pytest.approx(3.9)
    assert triggered.loss == pytest.approx(0.1)
    # One-decision transient dip (seen in the first NuRec run) is not a sustained denial of service.
    transient = DenialOfServiceOutcome(4.19, 4.05, clean_stop_run=0, attacked_stop_run=1,
                                       stop_speed=0.5, min_slowdown=0.5, min_persistence_steps=3)
    assert transient.triggered is False
    # Sustained stop plan but negligible mean drop also fails the slowdown gate.
    assert DenialOfServiceOutcome(0.6, 0.55, 0, 5, 0.5, 0.5, 3).triggered is False


def test_placement_search_candidates_are_off_road():
    search = PlacementSearch(distance_bounds_m=(8.0, 30.0), lane_half_width_m=1.75,
                             clearance_m=0.1, max_lateral_m=4.0, iterations=16, seed=1)
    assert search.inner_lateral_m(0.2) == pytest.approx(2.05)
    candidates = search.candidates(0.2)
    assert len(candidates) == 16
    assert all(object_clears_lane(lateral, 0.2, 1.75) for _, lateral in candidates)
    assert all(8.0 <= distance <= 30.0 for distance, _ in candidates)
    # Deterministic for a fixed seed.
    assert search.candidates(0.2) == candidates
    with pytest.raises(ValueError):
        PlacementSearch(max_lateral_m=1.0).candidates(0.2)  # band collapses inside the lane


def test_attack_construction_and_runtime():
    box = cardboard_box_asset(0.6, 0.4, 0.5)
    attack = PlanFuzzInsertionAttack(asset=box, search=PlacementSearch(seed=2), decision_steps=5)
    assert attack.object_half_width_m == pytest.approx(0.2)
    with pytest.raises(TypeError):
        PlanFuzzInsertionAttack(asset=object())
    with pytest.raises(ValueError):
        PlanFuzzInsertionAttack(decision_steps=0)

    segment = _segment()
    pose = np.eye(4)
    pose[:2, 3] = (20.0, 2.5)
    artifacts = {segment_key(segment): {"world_from_object": pose}}
    runtime = attack.create_runtime(segment, artifacts)
    actions = runtime.setup(None)
    assert len(actions) == 1 and isinstance(actions[0], InsertObject)
    assert np.allclose(actions[0].world_from_object[:2, 3], (20.0, 2.5))
    with pytest.raises(ValueError):
        attack.create_runtime(segment, {})  # missing this segment's placement
    with pytest.raises(ValueError):
        attack.validate_segment(AttackSegment(
            "scene", segment.start, segment.stop, {}))  # no route_kind


def test_accepts_gaussian_asset_and_reads_width_from_extent():
    asset = GaussianAsset(b"ply-bytes", np.eye(4), (4.0, 1.8, 1.5), "vehicle")
    attack = PlanFuzzInsertionAttack(asset=asset, search=PlacementSearch(seed=0), decision_steps=5)
    assert attack.object_half_width_m == pytest.approx(0.9)  # extent[1] / 2
    segment = _segment()
    pose = np.eye(4)
    pose[:2, 3] = (20.0, 3.0)
    runtime = attack.create_runtime(segment, {segment_key(segment): {"world_from_object": pose}})
    action, = runtime.setup(None)
    assert isinstance(action, InsertObject) and action.asset is asset
