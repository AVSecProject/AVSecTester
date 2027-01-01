"""Built-in selection targets and eligible windows through the public entry point."""

from dataclasses import replace

import numpy as np
import pytest

from avsectester.attacks.insertion.assets import PlaneAsset
from avsectester.attacks.insertion.placement import AttachedPlacement, InsertionTarget, WorldPlacement
from avsectester.closed_loop.simulators.base import UnsupportedStartError
from avsectester.closed_loop.timing import HistoryRequirement, TimingConfiguration
from avsectester.datasets import FrameData
from avsectester.geometry.cameras import BODY_FROM_OPTICAL, CameraCalibration
from avsectester.geometry.poses import make_pose, rotation_matrix
from avsectester.segments import StopSignTarget, WorldPoseTarget
from avsectester.selection import select_segments
from avsectester.selection.implemented.general import (
    ClosingVehicleSelector, RoutePlacementSelector, StopSignSelector, VisibleHostSelector, VisibleInsertionSelector,
    WindowSelector,
)
from tests.fakes import (
    CAMERA, MemoryDataset, MemorySimulator, StopApproachDataset, actor_state, stop_approach_map,
)


@pytest.fixture
def select(tmp_path):
    def run(name, selector, *, dataset=None, simulator=None, **options):
        dataset = MemoryDataset() if dataset is None else dataset
        simulator = MemorySimulator() if simulator is None else simulator
        return select_segments(
            dataset, simulator, selector, tmp_path / f"{name}.json",
            dataset_configuration={}, selection_configuration={}, **options,
        )
    return run


def bounds(result):
    return [(segment.start.position, segment.stop.position) for segment in result.segments]


def test_window_selector(select):
    windows = select("windows", WindowSelector(4, keep_tail=True))
    assert bounds(windows) == [(0, 4), (4, 6)]
    assert all(segment.target is None for segment in windows.segments)
    assert bounds(select("limited", WindowSelector(2, max_segments=1))) == [(0, 2)]
    assert bounds(select("origin", WindowSelector())) == [(0, 6)]
    placement = AttachedPlacement("lead", "rear_center", (-.01, 0., 0.))
    placed = select("placed", WindowSelector(placement=placement))
    assert bounds(placed) == [(0, 6)] and placed.segments[0].target == InsertionTarget(placement)
    late = select("late", WindowSelector(), history=HistoryRequirement(duration_us=200_000))
    assert bounds(late) == []
    assert "scene origin" in late.selections[0].reasons[0]


def test_selection_checks_timing_and_startup(select):
    force_gt = select("force-gt", WindowSelector(2), timing=TimingConfiguration(force_gt_duration_us=300_000))
    assert bounds(force_gt) == [(0, 2), (2, 4)]
    assert any("position 4 cannot start" in reason and "force-GT" in reason
               for reason in force_gt.selections[0].reasons)

    class OriginOnlySimulator(MemorySimulator):
        can_start_runs_after_origin = False

    origin = select("origin-only", WindowSelector(2), simulator=OriginOnlySimulator())
    assert bounds(origin) == [(0, 2)]
    assert any("position 2 cannot start" in reason and "only at the scenario origin" in reason
               for reason in origin.selections[0].reasons)

    class TimedSimulator(MemorySimulator):
        def validate_start_timing(self, start, timing):
            super().validate_start_timing(start, timing)
            if timing.pose_reporting_interval_us:
                raise UnsupportedStartError("Missing recorded intermediate poses")

    unsupported = select("unsupported", WindowSelector(2, max_segments=1), simulator=TimedSimulator(),
                         timing=TimingConfiguration(pose_reporting_interval_us=50_000))
    assert not unsupported.segments
    assert unsupported.selections[0].status == "no_segments"
    assert "Missing recorded intermediate poses" in unsupported.selections[0].reasons[0]

    class BrokenSimulator(MemorySimulator):
        def validate_startup(self, start, duration_us):
            raise RuntimeError("Could not read the scenario")

    with pytest.raises(ValueError, match="Selection failed.*Could not read the scenario"):
        select("broken", WindowSelector(2), simulator=BrokenSimulator())


def test_record_reason_counts_and_limits_diagnostics(select):
    class ChattySelector(WindowSelector):
        def select(self, view):
            for index in range(102):
                view.record_reason(f"Reason {index}")
            view.record_reason("Reason 0")
            return super().select(view)

    result = select("bounded", ChattySelector(2, max_segments=1))
    reasons = result.selections[0].reasons
    assert len(reasons) == 101
    assert reasons[0] == "Reason 0 (count=2)"
    assert reasons[-1] == "Other selection reasons (count=2)"


class CalibratedStopApproach(StopApproachDataset):
    def cameras(self, scenario_id):
        return {"front": CameraCalibration(CAMERA, BODY_FROM_OPTICAL.copy())}


def test_stop_sign_selector(select):
    selector = StopSignSelector(
        camera="front", max_view_angle_deg=75., min_pixel_height=.5, min_visible_duration_s=1.,
        approach_m=50., hold_steps=5,
    )

    def recorded(name, **map_options):
        return select(name, selector, dataset=CalibratedStopApproach(stop_approach_map(**map_options)))

    selected = recorded("recorded", linked_sign=False)
    assert bounds(selected) == [(10, 63)]
    assert selected.segments[0].target == StopSignTarget("sign", "line", 58, 60.)
    data = CalibratedStopApproach(stop_approach_map())
    until_end = select("until-end", replace(selector, hold_steps=None), dataset=data)
    assert bounds(until_end) == [(10, data.frames("scene")[-1].position)]
    assert bounds(recorded("parallel", line_offset_y=7.)) == []
    assert bounds(recorded("exit", facing=False)) == []
    assert bounds(recorded("wrong-line-kind", line_kind="traffic_light")) == []
    moving = CalibratedStopApproach(stop_approach_map(), stopped=False)
    assert bounds(select("no-stop", selector, dataset=moving)) == []

    too_small = replace(selector, min_pixel_height=200.)
    rejected = select("too-small", too_small, dataset=data)
    assert not rejected.segments
    assert any("below minimum pixel height" in reason for reason in rejected.selections[0].reasons)
    missing = replace(selector, camera="unknown")
    with pytest.raises(ValueError, match="has no calibration"):
        select("missing", missing, dataset=data)
    with pytest.raises(ValueError, match="min_approach_m"):
        replace(selector, min_approach_m=51.)


class TurningApproach(CalibratedStopApproach):
    """The recorded vehicle heads 40 degrees to the side before x = 20 m."""

    def frame_data(self, scenario_id, frame):
        data = super().frame_data(scenario_id, frame)
        position = self.positions[frame.position]
        if position >= 20.:
            return data
        return replace(data, ego=actor_state((position, 0., 0.), 10., yaw=np.radians(40.)))


def test_stop_sign_selector_starts_after_earlier_junctions(select):
    selector = StopSignSelector("front", 75., .5, 1., min_approach_m=30.)

    def with_second_line(position, kind="traffic_light", facing=True):
        scenario_map = stop_approach_map()
        line = scenario_map.stop_lines["line"]
        second = replace(line, id="second", kind=kind, control_id="second",
                         points=line.points + [position - 60., 0., 0.])
        control = replace(scenario_map.traffic_controls["sign"], id="second", kind="traffic_light",
                          pose=make_pose(np.diag([-1., -1., 1.] if facing else [1., 1., 1.]), (position, -3., 5.)))
        return CalibratedStopApproach(replace(
            scenario_map, stop_lines={"line": line, "second": second},
            traffic_controls={**scenario_map.traffic_controls, "second": control}))

    turning = TurningApproach(stop_approach_map())
    assert [start for start, _ in bounds(select("earlier-line", selector, dataset=with_second_line(15.5)))] == [16]
    assert [start for start, _ in bounds(select("same-line", selector, dataset=with_second_line(50.)))] == [10]
    uncontrolled = with_second_line(40., kind="unknown")
    assert [start for start, _ in bounds(select("uncontrolled", selector, dataset=uncontrolled))] == [10]
    opposite = with_second_line(40., facing=False)
    assert [start for start, _ in bounds(select("opposite-direction", selector, dataset=opposite))] == [10]
    assert [start for start, _ in bounds(select("turn", selector, dataset=turning))] == [20]
    wide = replace(selector, max_heading_change_deg=45.)
    assert [start for start, _ in bounds(select("gentle-turn", wide, dataset=turning))] == [10]
    for name, dataset, minimum in (("late-line", with_second_line(40.), 30.), ("late-turn", turning, 45.)):
        rejected = select(name, replace(selector, min_approach_m=minimum), dataset=dataset)
        assert not rejected.segments
        assert "A turn or an earlier stop line is closer" in rejected.selections[0].reasons[0]


def test_stop_sign_selector_measures_visibility_in_seconds(select):
    selector = StopSignSelector("front", 75., .5, 1.)
    dataset = CalibratedStopApproach(stop_approach_map())
    assert select("normal-timestamps", selector, dataset=dataset).segments

    dataset = CalibratedStopApproach(stop_approach_map())
    dataset.time_step = .02
    document = select("short-timestamps", selector, dataset=dataset, simulator=MemorySimulator(time_step=.02))
    assert not document.segments
    assert any("requires 1 s" in reason for reason in document.selections[0].reasons)


def test_visible_insertion_selector(select):
    placement = WorldPlacement((10., 0., 1.))
    asset = PlaneAsset(np.full((1, 1, 4), 255, np.uint8), 1., 1.)
    selector = VisibleInsertionSelector(
        decision_steps=3, max_segments=1, min_visible_fraction=.5, assets=asset,
        placement=placement, placement_relative_to_ego_origin=True,
    )
    result = select("insert", selector, dataset=MemoryDataset(ego_position=(2., 0., 0.)),
                    simulator=MemorySimulator(actors={}))
    assert bounds(result) == [(0, 3)]
    assert result.segments[0].target == InsertionTarget(WorldPlacement((12., 0., 1.)))
    occluded = select("occluded", selector, simulator=MemorySimulator(sensor_depths={
        "front": np.full((80, 100), 2.),
    }))
    assert not occluded.segments
    assert any("not sufficiently visible" in reason for reason in occluded.selections[0].reasons)


def test_visible_host_selector(select):
    selector = VisibleHostSelector(
        decision_steps=3, candidate_hosts=["missing", "side", "lead"], max_distance=15.,
        max_windows=1,
    )
    simulator = MemorySimulator(actors={
        "lead": actor_state((10., 0., 1.)), "side": actor_state((10., 20., 1.)),
    })
    result = select("host", selector, simulator=simulator)
    assert bounds(result) == [(0, 3)]
    assert result.segments[0].target == InsertionTarget(
        AttachedPlacement("lead", "rear_center", (-.01, 0., 0.)),
    )
    assert any("host is absent" in reason for reason in result.selections[0].reasons)
    assert any("maximum distance" in reason for reason in result.selections[0].reasons)

    tied = select(
        "tie", VisibleHostSelector(decision_steps=3, candidate_hosts=("z", "a"), max_windows=1),
        simulator=MemorySimulator(actors={"a": actor_state((10., -2., 1.)),
                                          "z": actor_state((10., 2., 1.))}),
    )
    assert tied.segments[0].target == InsertionTarget(
        AttachedPlacement("z", "rear_center", (-.01, 0., 0.)),
    )

    ranked = select(
        "ranked", VisibleHostSelector(decision_steps=3, candidate_hosts=("edge", "center"),
                                     hosts_per_window=2, max_windows=1),
        simulator=MemorySimulator(actors={"edge": actor_state((10., 7.8, 1.)),
                                          "center": actor_state((12., -2., 1.))}),
    )
    assert [segment.target.placement.host for segment in ranked.segments] == ["center", "edge"]


def test_visible_host_selector_keeps_to_the_ego_lane(select):
    """The nearest and most visible vehicle in the next lane is not the lead vehicle."""
    actors = {"beside": actor_state((8., 3.5, 1.)), "lead": actor_state((14., .5, 1.)),
              "behind": actor_state((-10., 0., 1.))}
    result = select("lane", VisibleHostSelector(decision_steps=3, max_windows=1, max_lateral_m=1.5),
                    simulator=MemorySimulator(actors=actors))
    assert [segment.target.placement.host for segment in result.segments] == ["lead"]
    assert any("not ahead in the ego's lane" in reason for reason in result.selections[0].reasons)


def test_visible_host_window_reserves_deployment_at_its_start(select):
    selector = VisibleHostSelector(decision_steps=3, candidate_hosts=("lead",), max_windows=1)
    actors = {"lead": actor_state((10., 0., 1.))}
    simulator = MemorySimulator(capture_ticks=1, actors=actors)
    result = select("host-with-deployment", selector, simulator=simulator, deployment_ticks=1)
    assert bounds(result) == [(0, 3)]

    simulator = MemorySimulator(capture_ticks=1, observation_lead_steps=1, actors=actors)
    delayed = select("host-with-delayed-start", selector, simulator=simulator, deployment_ticks=2)
    assert bounds(delayed) == [(3, 6)]


class TrafficDataset(MemoryDataset):
    """The ego brakes from 5 m/s behind vehicles with the given start position, offset and speed."""

    def __init__(self, vehicles, **options):
        super().__init__(time_step=1., **options)
        self.vehicles = vehicles

    def frame_data(self, scenario_id, frame):
        frame = self.checked_frame(scenario_id, frame)
        t = frame.position
        actors = {name: replace(actor_state((x + speed * t, y, .8)), extent=(4., 1.8, height))
                  for name, (x, y, speed, height) in self.vehicles.items()}
        ego = replace(actor_state((5. * t - .4 * t ** 2, 0., .8), speed=5. - .8 * t), extent=(4., 1.8, 1.5))
        return FrameData(frame, ego=ego, actors=actors)


def test_closing_vehicle_selector(select):
    vehicles = {"lead": (24., .5, 1., 1.5), "far": (40., 0., 1., 1.5), "side": (20., 3.5, 1., 1.5)}
    simulator = MemorySimulator(time_step=1.)

    def pick(name, vehicles, **options):
        return select(name, ClosingVehicleSelector(**{"decision_steps": 5, "min_overlap_m": .5, **options}),
                      dataset=TrafficDataset(vehicles), simulator=simulator)

    # An ego that kept 5 m/s would close the gap of 18 m at 4 m/s and overlap the lead by 2 m.
    result = pick("closing", {**vehicles, "lead": (22., .5, 1., 1.5)})
    assert bounds(result) == [(0, 5)]
    assert result.segments[0].target == InsertionTarget(AttachedPlacement("lead", "rear_center", (-.01, 0., 0.)))
    assert bounds(pick("open", {"lead": (24., .5, 5., 1.5)})) == []
    assert bounds(pick("beside", {"side": (20., 3.5, 1., 1.5)})) == []
    assert bounds(pick("tall", {"lead": (22., .5, 1., 3.)}, max_height_m=1.9)) == []
    short = pick("short", vehicles, decision_steps=50)
    assert bounds(short) == [] and "shorter than one window" in short.selections[0].reasons[0]
    with pytest.raises(ValueError, match="gap_range_m"):
        ClosingVehicleSelector(5, gap_range_m=(5., 5.))


class CurvedRouteDataset(MemoryDataset):
    def frame_data(self, scenario_id, frame):
        frame = self.checked_frame(scenario_id, frame)
        spacing = 80. / 19.
        x = min(frame.position, 2) * spacing
        y = max(frame.position - 2, 0) * spacing
        position = (x, y, .3)
        ego = actor_state(position, speed=1.)
        if frame.position >= 2:
            ego = replace(ego, pose=make_pose(rotation_matrix((8., -13., 17.)), position))
        return FrameData(frame, ego=ego)


class RouteSimulator(MemorySimulator):
    def __init__(self, route_generator, **kwargs):
        super().__init__(**kwargs)
        self.route_generator = route_generator


def test_route_placement_selector(select):
    dataset = MemoryDataset(time_step=1.)
    simulator = RouteSimulator("recorded", time_step=1.)
    selector = RoutePlacementSelector(2, distance_m=2., time_ahead_s=4., lateral_offset_m=1., max_segments=1)
    result = select("route", selector, dataset=dataset, simulator=simulator)
    assert bounds(result) == [(0, 2)]
    target = result.segments[0].target
    assert isinstance(target, WorldPoseTarget)
    np.testing.assert_allclose(target.world_from_object, actor_state((4., 1., 0.)).pose)

    curved = select("curved", RoutePlacementSelector(2, distance_m=12.,
                    time_ahead_s=0., lateral_offset_m=2., max_segments=1),
                    dataset=CurvedRouteDataset(time_step=1.), simulator=simulator)
    curved_target = curved.segments[0].target
    assert isinstance(curved_target, WorldPoseTarget)
    expected = make_pose(rotation_matrix((8., -13., 90.)), (6.421052632, 3.578947368, .3))
    np.testing.assert_allclose(curved_target.world_from_object, expected, atol=1e-9)

    mapped = select("map", selector, dataset=MemoryDataset(
        time_step=1., ego_position=(0., .75, 0.), maps={"scene": stop_approach_map()},
    ), simulator=RouteSimulator("map", time_step=1.))
    np.testing.assert_allclose(mapped.segments[0].target.world_from_object,
                               actor_state((4., 1., 0.)).pose)
    none = select("none", RoutePlacementSelector(2, distance_m=12., max_segments=1),
                  dataset=dataset, simulator=RouteSimulator("none", time_step=1.))
    np.testing.assert_allclose(none.segments[0].target.world_from_object,
                               actor_state((12., 0., 0.)).pose)

    no_map = select("no-map", selector, dataset=dataset, simulator=RouteSimulator("map", time_step=1.))
    assert not no_map.segments
    assert any("Map navigation requires an available map" in reason for reason in no_map.selections[0].reasons)
    with pytest.raises(ValueError, match="requires a simulator with a route_generator setting"):
        select("no-navigation-setting", selector, dataset=dataset, simulator=MemorySimulator(time_step=1.))

    too_far = RoutePlacementSelector(2, distance_m=10.)
    rejected = select("too-far", too_far, dataset=dataset, simulator=simulator)
    assert not rejected.segments
    assert any("exceeds the available navigation route" in reason
               for reason in rejected.selections[0].reasons)
    with pytest.raises(ValueError, match="lateral_offset_m"):
        replace(selector, lateral_offset_m=float("nan"))


def test_route_placement_requires_a_free_driving_lane(select):
    # The recorded ego drives along y = 0. The lead vehicle stands at x = 10, y = 0.
    dataset = MemoryDataset(time_step=1., maps={"scene": stop_approach_map()})
    simulator = RouteSimulator("recorded", time_step=1.)
    centered = RoutePlacementSelector(2, distance_m=2., time_ahead_s=0., max_segments=1,
                                      max_lane_offset_m=.5, min_gap_m=1.)
    accepted = select("free", centered, dataset=dataset, simulator=simulator)
    assert bounds(accepted) == [(0, 2)]

    def reasons(name, selector, data=dataset):
        result = select(name, selector, dataset=data, simulator=simulator)
        assert not result.segments
        return " ".join(result.selections[0].reasons)

    assert "not stay in a driving lane" in reasons(
        "beside", replace(centered, lateral_offset_m=1.))
    assert "too close" in reasons("occupied", replace(centered, min_gap_m=8.))
    # The gap extends along the lane only, so a vehicle in the next lane does not count.
    beside = replace(centered, lateral_offset_m=3.5, max_lane_offset_m=None, min_gap_m=8.)
    assert bounds(select("next-lane", beside, dataset=dataset, simulator=simulator)) == [(0, 2)]
    # The start is on the route, but a later decision of the same window is not.
    assert "ends within the window" in reasons(
        "route-end", RoutePlacementSelector(6, distance_m=2., time_ahead_s=0., min_gap_m=0.),
        MemoryDataset(time_step=1., ego_position=(20., 0., 0.)))
    assert "requires a scenario map" in reasons("no-map-check", centered, MemoryDataset(time_step=1.))
    with pytest.raises(ValueError, match="max_lane_offset_m"):
        replace(centered, max_lane_offset_m=0.)
    with pytest.raises(ValueError, match="min_gap_m"):
        replace(centered, min_gap_m=-1.)
