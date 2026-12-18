"""Behavior tests for the PlanFuzz insertion attack through its public interface.

The attack's internal placement, objective and search helpers are exercised indirectly by running
the offline phase with fake closed-loop services, as the experiment does, rather than imported
directly. Only the attack, its ``PlacementSearch`` option type and the benign ``cardboard_box_asset``
are public.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest

from avsectester.attack import OfflineContext
from avsectester.attack.insertion import InsertObject
from avsectester.datasets.base import FrameReference
from avsectester.rendering import DiffusionHarmonizer, ExposureHarmonizer, GaussianAsset
from avsectester.segments import ScenarioSegment
from avsectester.implemented_attacks.plan_fuzz_insertion_attack import PlanFuzzInsertionAttack
from avsectester.implemented_attacks.plan_fuzz_insertion_attack.assets import cardboard_box_asset
from avsectester.implemented_attacks.plan_fuzz_insertion_attack.search import PlacementSearch


def _segment(scenario_id="scene", start=0, stop=8):
    start_ref = FrameReference(scenario_id, start, start, float(start))
    stop_ref = FrameReference(scenario_id, stop, stop, float(stop))
    return ScenarioSegment(scenario_id, start_ref, stop_ref)


def _command(speeds_mps):
    trajectory = [((0.0, 0.0, 0.0), None, 0)]
    for index, speed in enumerate(speeds_mps):
        previous = trajectory[-1][0]
        trajectory.append(((previous[0] + speed, 0.0, 0.0), None, (index + 1) * 1_000_000))
    return type("Command", (), {"trajectory": trajectory})()


def _step(speed):
    return type("Step", (), {"produced_command": _command([speed, speed]), "force_gt": False})()


def _straight_route_poses(count=12, spacing_m=2.0):
    poses = np.repeat(np.eye(4)[None], count, axis=0).astype(float)
    poses[:, 0, 3] = np.arange(count) * spacing_m  # ego travels along +X
    return poses


class _FakeStart:
    def __init__(self, poses):
        self.recorded_ego = [type("State", (), {"pose": pose})() for pose in poses]
        self.scenario_map = None


class _FakeDataset:
    def __init__(self, poses):
        self._poses = poses

    def scenario_start(self, scenario_id, frame):
        return _FakeStart(self._poses)


class _FakeSimulator:
    route_generator = "none"  # extrapolate the start heading, no map needed


class _FakeSession:
    """Return a planned-speed rollout; the attacked speed depends on the inserted pose."""

    def __init__(self, attacked_speed, *, clean_speed=5.0, steps=5):
        self._attacked = attacked_speed
        self._clean = clean_speed
        self._steps = steps

    def rollout(self, request):
        if request.artifacts is None:  # the clean baseline
            speed = self._clean
        else:
            pose = next(iter(request.artifacts.values()))["world_from_object"]
            speed = self._attacked(pose) if callable(self._attacked) else self._attacked
        log_steps = [_step(speed) for _ in range(self._steps)]
        return type("Log", (), {"status": "completed", "steps": log_steps})()


class _FakeServices:
    def __init__(self, poses, session):
        self.dataset = _FakeDataset(poses)
        self.simulator = _FakeSimulator()
        self._session = session

    @contextmanager
    def session(self, seed):
        yield self._session


def _near_attack(asset=None):
    search = PlacementSearch(distance_bounds_m=(5.0, 20.0), lane_half_width_m=0.5, clearance_m=0.0,
                             max_lateral_m=4.0, iterations=8, seed=0)
    return PlanFuzzInsertionAttack(asset=asset or cardboard_box_asset(0.6, 0.5, 0.9), search=search)


def _run_offline(attack, session):
    segment = _segment()
    context = OfflineContext(services=_FakeServices(_straight_route_poses(), session),
                             segments=(segment,))
    return segment, attack.run_offline(context)


def test_cardboard_box_asset_extent_and_faces():
    box = cardboard_box_asset(0.6, 0.4, 0.5)
    assert box.extent == (0.6, 0.4, 0.5)
    assert len(box.surfaces) == 5  # four sides and a top
    with pytest.raises(ValueError):
        cardboard_box_asset(0.0, 0.4, 0.5)


def test_placement_search_candidates_are_off_road():
    search = PlacementSearch(distance_bounds_m=(8.0, 30.0), lane_half_width_m=1.75,
                             clearance_m=0.1, max_lateral_m=4.0, iterations=16, seed=1)
    assert search.inner_lateral_m(0.2) == pytest.approx(2.05)
    candidates = search.candidates(0.2)
    assert len(candidates) == 16
    # Every sample keeps the object's near edge outside the lane and inside the distance band.
    assert all(abs(lateral) - 0.2 >= 1.75 for _, lateral in candidates)
    assert all(8.0 <= distance <= 30.0 for distance, _ in candidates)
    assert search.candidates(0.2) == candidates  # deterministic for a fixed seed
    with pytest.raises(ValueError):
        PlacementSearch(max_lateral_m=1.0).candidates(0.2)  # band collapses inside the lane


def test_attack_construction_rejects_bad_inputs():
    attack = PlanFuzzInsertionAttack(asset=cardboard_box_asset(0.6, 0.4, 0.5),
                                     search=PlacementSearch(seed=2))
    assert attack.object_half_width_m == pytest.approx(0.2)
    assert attack.target_type is None  # windows are supplied by the experiment's selector
    with pytest.raises(TypeError):
        PlanFuzzInsertionAttack(asset=object())
    with pytest.raises(ValueError):
        PlanFuzzInsertionAttack(object_id="")
    with pytest.raises(ValueError):
        attack.create_runtime(_segment(), {}, None)  # no placement prepared for this segment


def test_run_offline_searches_and_chooses_a_slowing_placement():
    """The offline phase runs the search through the attack and stores a per-segment placement."""
    # An object closer to the route plans a slower speed, stopping near the band edge.
    attack = _near_attack()
    session = _FakeSession(lambda pose: max(0.0, abs(float(pose[1, 3])) - 0.75))
    segment, artifacts = _run_offline(attack, session)

    assert len(artifacts) == 1
    chosen = next(iter(artifacts.values()))
    assert chosen["attacked_mean_speed_mps"] < chosen["clean_mean_speed_mps"]
    assert chosen["slowdown_mps"] > 0.0
    assert chosen["triggered"] is True
    # The chosen placement deploys through the same create_runtime path the experiment uses.
    action, = attack.create_runtime(segment, artifacts, None).setup(None)
    assert isinstance(action, InsertObject)
    assert np.allclose(action.world_from_object, chosen["world_from_object"])


def test_run_offline_reports_no_trigger_without_sustained_slowdown():
    """A small, non-stopping speed drop is not a denial of service."""
    attack = _near_attack()
    _, artifacts = _run_offline(attack, _FakeSession(4.6))  # above the stop threshold, tiny drop
    chosen = next(iter(artifacts.values()))
    assert chosen["triggered"] is False
    assert chosen["slowdown_mps"] == pytest.approx(0.4, abs=1e-6)


def test_run_offline_without_segments_is_empty():
    attack = _near_attack()
    context = OfflineContext(services=_FakeServices(_straight_route_poses(), _FakeSession(0.0)),
                             segments=())
    assert attack.run_offline(context) == {}


def test_object_harmonizer_accepted_frame_harmonizer_rejected():
    """The object may carry an object-scoped harmonizer; a frame harmonizer belongs on the simulator.

    A frame harmonizer (e.g. DiffusionHarmonizer, configured on the simulator) adjusts the whole
    inserted object, so attaching one to the object is rejected at construction. Without an object
    harmonizer the inserted object is compatible with a simulator frame harmonizer, which is how the
    harmonized run config is set up.
    """
    box = cardboard_box_asset(0.6, 0.5, 0.9)
    session = _FakeSession(lambda pose: max(0.0, abs(float(pose[1, 3])) - 0.75))

    plain = _near_attack(box)
    segment, artifacts = _run_offline(plain, session)
    action, = plain.create_runtime(segment, artifacts, None).setup(None)
    assert action.harmonizer is None  # no object harmonizer -> works under a frame harmonizer

    harmonized = PlanFuzzInsertionAttack(asset=box, harmonizer=ExposureHarmonizer(),
                                         search=plain.search)
    action, = harmonized.create_runtime(segment, artifacts, None).setup(None)
    assert isinstance(action.harmonizer, ExposureHarmonizer)

    with pytest.raises(ValueError, match="whole camera frame"):
        PlanFuzzInsertionAttack(asset=box, harmonizer=DiffusionHarmonizer(), search=plain.search)


def test_accepts_gaussian_asset_and_reads_width_from_extent():
    asset = GaussianAsset(b"ply-bytes", np.eye(4), (4.0, 1.8, 1.5), "vehicle")
    attack = _near_attack(asset)
    assert attack.object_half_width_m == pytest.approx(0.9)  # extent[1] / 2
    session = _FakeSession(lambda pose: max(0.0, abs(float(pose[1, 3])) - 2.65))
    segment, artifacts = _run_offline(attack, session)
    action, = attack.create_runtime(segment, artifacts, None).setup(None)
    assert isinstance(action, InsertObject) and action.asset is asset
