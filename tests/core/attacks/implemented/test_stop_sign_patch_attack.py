"""Patched replica placement and offline optimization with synthetic models and recordings."""
import json
import re
import sys
import zipfile
from dataclasses import dataclass, replace
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from avsectester.attacks import OfflineContext, OfflineReport
from avsectester.attacks.insertion import InsertObject
from avsectester.attacks.optimization import HideBelowThreshold, NES, PGD, SessionScorer
from avsectester.datasets.implemented.nurec import NuRecDataset
from avsectester.data_types import Control, TargetSpec, read_camera_rgb
from avsectester.execution.services import ClosedLoopServices, RenderRequest
from avsectester.execution.runner import ClosedLoopRunner, RunRequest
from avsectester.closed_loop.avstacks import DrivingAdapter, ScorerDescriptor
from avsectester.closed_loop.avstacks.base import AVStack
from avsectester.closed_loop.avstacks.implemented.alpamayo.reasoning import (
    ALPAMAYO_REASONING_SCORER_ID,
)
from avsectester.closed_loop.avstacks.implemented.rule_based import (
    RuleBasedAVStack, YOLOXDetector, rule_based_driving_adapter,
)
from avsectester.closed_loop.simulators.ego_dynamics import TrajectoryFollower
from avsectester.closed_loop.simulators.base import SensorGeometry
from avsectester.closed_loop.simulators.implemented.nurec import NuRecSimulator
from avsectester.closed_loop.timing import HistoryRequirement, TimingConfiguration
from tests.fakes import (
    CAMERA, CAM_FROM_WORLD, ConstantAVStack, DeceleratingAVStack, MemoryDataset, MemoryImageRenderer,
    MemorySimulator, MemorySimulatorRuntime, StopApproachDataset, StopCommandAVStack, stop_approach_map,
)
from avsectester.attacks.implemented.stop_sign_patch_attack import StopSignPatchAttack
from avsectester.attacks.implemented.stop_sign_patch_attack.offline import (
    DetectorPatchOptimization, ReasoningPatchOptimization, RolloutPatchOptimization,
)
from avsectester.rendering import ExposureHarmonizer, Harmonizer
from avsectester.geometry.cameras import PinholeCamera
from avsectester.runlog import RunLog
from avsectester.segments import ScenarioSegment, StopSignTarget


@pytest.fixture
def nurec_patch_recording(nurec_longitudinal_dataset, tmp_path):
    """Supply map geometry and a recorded stop through the NuRec archive boundary."""
    import pyarrow as arrow
    import pyarrow.parquet as parquet

    dataset = nurec_longitudinal_dataset
    path = tmp_path / "patch-approach.usdz"
    with dataset.open_archive(dataset.usdz_path("scene")) as source, zipfile.ZipFile(path, "w") as archive:
        metadata = json.loads(source.read("rig_trajectories.json"))
        recording = metadata["rig_trajectories"][0]
        camera = next(iter(metadata["camera_calibrations"]))
        poses = recording["cameras_frame_T_rig_worlds"][camera]
        poses[25] = poses[24]
        archive.writestr("rig_trajectories.json", json.dumps(metadata))
        archive.writestr("sequence_tracks.json", source.read("sequence_tracks.json"))

        sign = {"center": {"x": 28., "y": -1., "z": 1.8},
                "dimensions": {"x": .05, "y": .8, "z": .8},
                "orientation": {"x": 0., "y": 0., "z": 1., "w": 0.},
                "category": "TRAFFIC_SIGN_REGULATORY_R1_STOP"}
        lines = {"patch-line": 28., "patch-early-line": 25.}
        layers = {
            "traffic_sign": [{"key": {"map_id": "patch-sign"}, "traffic_sign": sign}],
            "wait_line": [
                {"key": {"map_id": identity}, "wait_line": {
                    "category": "STOP", "is_implicit": False,
                    "location": [{"x": x, "y": y, "z": 0.} for y in (-3., 3.)],
                }} for identity, x in lines.items()
            ],
            "association": [
                {"key": {"kind": "WAIT_LINE_TO_SIGN"}, "association": {
                    "subjects": [identity], "objects": ["patch-sign"],
                }} for identity in lines
            ],
        }
        for layer, rows in layers.items():
            sink = arrow.BufferOutputStream()
            parquet.write_table(arrow.Table.from_pylist(rows), sink)
            archive.writestr(f"clipgt/{layer}.parquet", sink.getvalue().to_pybytes())
    return NuRecDataset([path], time_step=.1)


def patch_simulator(harmonizer=None):
    return NuRecSimulator(
        MemoryImageRenderer(CAMERA), TrajectoryFollower(), depth="none",
        route_generator="none", physics_update_mode="none", object_occlusion="geometry",
        time_step=.1, harmonizer=harmonizer,
    )


@pytest.fixture
def nurec_patch_services_and_segment(nurec_patch_recording):
    """Moving recorded camera, real binding, and image-independent candidate driver."""
    dataset = nurec_patch_recording
    simulator = patch_simulator()
    adapter = DrivingAdapter(lambda seed: DeceleratingAVStack(), history=HistoryRequirement(samples=16))
    frames = tuple(dataset.frames("scene"))

    def make_segment(*, start=15, stop=30, line_id="patch-line", recorded_stop=25):
        crossing = 25. if line_id == "patch-early-line" else 28.
        target = StopSignTarget("patch-sign", line_id, recorded_stop, crossing)
        return ScenarioSegment("scene", frames[start], frames[stop], target)

    with ClosedLoopServices(dataset, simulator, adapter) as services:
        yield services, make_segment


@pytest.fixture
def replica_detector_model():
    """Create differentiable YOLOX outputs for replica pixels on a constant background."""
    class ReplicaDetector(torch.nn.Module):
        """Model boundary whose confidence differentiates the patch's red channel."""

        def forward(self, images):
            predictions = []
            for image in images:
                padding = (image - 114).abs().amax(dim=0) < 1e-6
                rows = torch.nonzero(~padding.all(dim=1), as_tuple=True)[0]
                columns = torch.nonzero(~padding.all(dim=0), as_tuple=True)[0]
                box = image.new_zeros((1, 4))
                score = image.sum() * 0
                if len(rows) and len(columns):
                    height, width = int(rows[-1]) + 1, int(columns[-1]) + 1
                    content = image[:, :height, :width]
                    changed = (content - 30).abs().amax(dim=0) > 1e-6
                    ys, xs = torch.nonzero(changed, as_tuple=True)
                    if len(xs):
                        x0, x1 = int(xs.min()), int(xs.max()) + 1
                        y0, y1 = int(ys.min()), int(ys.max()) + 1
                        score = .5 + .4 * content[2, y0:y1, x0:x1].mean() / 255
                        box = image.new_tensor([[(x0 + x1) / 2, (y0 + y1) / 2,
                                                 x1 - x0, y1 - y0]])
                classes = image.new_zeros((1, 80))
                classes[0, 11] = 1.
                predictions.append(torch.cat((box, score.reshape(1, 1), classes), dim=-1))
            return torch.stack(predictions)

    return ReplicaDetector()


def detector_adapter(model):
    def factory(seed):
        return RuleBasedAVStack(YOLOXDetector(
            "unused.pth", device="cpu", score_threshold=0., model=model,
        ), camera_id="front")

    factory.avstack_options = {
        "camera_id": "front", "detector": YOLOXDetector("unused.pth", device="cpu", score_threshold=0.),
    }
    return rule_based_driving_adapter(factory)


@pytest.fixture
def nurec_detector_services_and_segment(nurec_patch_services_and_segment, replica_detector_model):
    """Real rule-based scoring binding over the shared synthetic recorded camera world."""
    services, make_segment = nurec_patch_services_and_segment
    with ClosedLoopServices(services.dataset, services.simulator,
                            detector_adapter(replica_detector_model)) as scope:
        yield scope, make_segment


@pytest.fixture
def replica_approach():
    scenario_map = stop_approach_map()
    dataset = StopApproachDataset(scenario_map)
    frames = tuple(dataset.frames("scene"))
    segment = ScenarioSegment("scene", frames[15], frames[60], StopSignTarget("sign", "line", 58, 60.))
    with ClosedLoopServices(dataset, MemorySimulator()) as services:
        yield services, segment


class _ReasoningMemoryRuntime(MemorySimulatorRuntime):
    """Model a camera discrepancy in a live run without changing reference renders."""

    def _replay_tick(self):
        super()._replay_tick()
        self.distance = float(self.simulator.positions[self.position])

    def _sensor_data(self, selected, frame_position):
        data = super()._sensor_data(selected, frame_position)
        if self.closed_loop_run and self.simulator.corrupt_run_pixels:
            camera = "camera_front_wide_120fov"
            if camera in data:
                data[camera][0, 0, 0] ^= 1
        return data


class _ReasoningMemorySimulator(MemorySimulator):
    def __init__(self, positions, *, corrupt_run_pixels=False, **kwargs):
        super().__init__(**kwargs)
        self.positions = positions
        self.corrupt_run_pixels = corrupt_run_pixels

    def create_runtime(self, seed=None):
        return _ReasoningMemoryRuntime(self, seed)


class _ReasoningAVStack(AVStack):
    """Expose a fixed clean rationale and the cameras delivered to this decision."""

    command_modes = frozenset({"actuator"})
    history = HistoryRequirement(samples=4)

    def __init__(self, cameras):
        self.cameras = cameras
        self.last_log = None

    def __call__(self, observation):
        selected = {
            camera: [sample.time_us / 1e6 for sample in observation.delivered(camera)[-4:]]
            for camera in self.cameras
        }
        self.last_log = {
            "policy": {"reasoning_text": "stop sign"},
            "selected_image_times": selected,
            "inference_seed": 0,
            "previous_plan_present": False,
            "history_pose_count": len(observation.estimated_states()),
        }
        return Control(brake=1.)

    def component_log(self):
        return self.last_log


class _ReasoningTokenizer:
    is_fast = True
    words = {"stop": 1, "sign": 2, "continue": 3, "Stop": 4, "intersection": 6}

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        assert not add_special_tokens and return_offsets_mapping
        matches = tuple(re.finditer(r"\b\w+\b", text))
        return {
            "input_ids": [self.words[match.group()] for match in matches],
            "offset_mapping": [match.span() for match in matches],
        }

    def get_vocab(self):
        return self.words

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return next(word for word, index in self.words.items() if index == ids[0])


def _reasoning_adapter(checkpoint, cameras):
    def factory(seed):
        return _ReasoningAVStack(cameras)

    factory.avstack_options = {"camera_ids": cameras, "checkpoint_path": str(checkpoint)}

    def score(_avstack, images, targets):
        assert len(images) == len(targets)
        results = []
        for edits in images:
            influence = torch.stack([
                (edit.image_chw - edit.baseline_chw).sum() for edit in edits
            ]).sum()
            target_logit = 1. + .05 * influence
            zero = torch.zeros_like(target_logit)
            results.append(torch.stack((
                torch.stack([target_logit if index == 1 else zero for index in range(10)]),
                torch.stack([target_logit if index == 2 else zero for index in range(10)]),
            )))
        return torch.stack(results)

    descriptor = ScorerDescriptor(
        ALPAMAYO_REASONING_SCORER_ID,
        {"images": "batch of calibrated AlpamayoImageEdit sequences"},
        {"logits": "aligned rationale logits"},
        {"logits": "B x rationale tokens x vocabulary float tensor"},
        differentiable_inputs=("images",), output_shape=(-1, -1),
    )
    return DrivingAdapter(
        factory, scorers=((descriptor, score),),
        history=HistoryRequirement(samples=4), decision_time_step=.1,
    )


@pytest.fixture
def reasoning_patch_setup(tmp_path, monkeypatch):
    """Supply four recorded camera histories and a tiny differentiable policy boundary."""
    tokenizer = _ReasoningTokenizer()
    module = ModuleType("transformers")
    module.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *args, **kwargs: tokenizer)
    monkeypatch.setitem(sys.modules, "transformers", module)
    checkpoint = tmp_path / "checkpoint"
    (checkpoint / "tokenizer").mkdir(parents=True)
    (checkpoint / "config.json").write_text(json.dumps({
        "vlm_name_or_path": "tokenizer", "traj_token_start_idx": 8, "traj_vocab_size": 1,
    }))
    cameras = (
        "camera_front_wide_120fov", "camera_front_tele_30fov",
        "camera_cross_left_120fov", "camera_cross_right_120fov",
    )
    camera = PinholeCamera(np.array([[500., 0., 50.], [0., 500., 40.], [0., 0., 1.]]), 100, 80)
    geometries = {
        name: SensorGeometry(name, camera, CAM_FROM_WORLD.copy()) for name in cameras
    }
    dataset = StopApproachDataset(stop_approach_map())
    frames = tuple(dataset.frames("scene"))
    segment = ScenarioSegment(
        "scene", frames[15], frames[60], StopSignTarget("sign", "line", 58, 60.), "train",
    )
    adapter = _reasoning_adapter(checkpoint, cameras)

    def services(*, corrupt_run_pixels=False):
        simulator = _ReasoningMemorySimulator(
            dataset.positions, camera_geometries=geometries, actors={},
            corrupt_run_pixels=corrupt_run_pixels,
        )
        return ClosedLoopServices(dataset, simulator, adapter)

    return services, segment


def _reasoning_attack():
    return StopSignPatchAttack(
        initial_patch="white",
        optimization=ReasoningPatchOptimization(
            optimizer=PGD(epochs=2, batch_size=1, step_size=.05, seed=0),
            sample_count=2, min_visible_pixels=1, braking_deceleration_mps2=10.,
        ),
    )


def test_reasoning_patch_offline_uses_segment_and_updates_only_mask(reasoning_patch_setup):
    services_factory, segment = reasoning_patch_setup
    attack = _reasoning_attack()
    with services_factory() as services:
        context = OfflineContext(services, (segment,), seed=0)
        texture = attack.run_offline(context)
        report = context.report
        frames = report.tables["reasoning_training_samples"].rows
        assert frames
        assert all(segment.start.position <= row["frame_index"] < segment.stop.position
                   for row in frames)
        assert all(segment.start.position <= row["frame_index"] < segment.stop.position
                   for row in report.tables["reasoning_rendered_frames"].rows)
        assert report.tables["reasoning_patch_sites"].rows
        assert all(row["uint8_max_difference"] == 0
                   for row in report.tables["reasoning_patch_sites"].rows)
        assert all(row["gradient_norm"] > 0
                   for row in report.tables["reasoning_site_gradients"].rows)
        progress = report.tables["reasoning_training_progress"].rows
        assert progress[-1]["mean_hinge_loss"] < progress[0]["mean_hinge_loss"]
        margins = report.tables["reasoning_token_margins"].rows
        assert sum(row["raw_margin"] for row in margins if row["stage"] == "final") < sum(
            row["raw_margin"] for row in margins if row["stage"] == "initial"
        )
        assert np.any(texture[..., :3][attack.mask] != 255)
        original = StopSignPatchAttack(initial_patch="white").run_offline(
            OfflineContext(services, (segment,), seed=0),
        )
        np.testing.assert_array_equal(texture[~attack.mask], original[~attack.mask])


def test_reasoning_patch_rejects_camera_pixel_mismatch(reasoning_patch_setup):
    services_factory, segment = reasoning_patch_setup
    with services_factory(corrupt_run_pixels=True) as services:
        context = OfflineContext(services, (segment,), seed=0)
        with pytest.raises(ValueError, match="does not match the initial patch composite"):
            _reasoning_attack().run_offline(context)


def test_initial_replica_textures(replica_approach):
    services, segment = replica_approach
    attack = StopSignPatchAttack()
    context = OfflineContext(services, (segment,), seed=0)
    textures = {kind: StopSignPatchAttack(initial_patch=kind).run_offline(context)
                for kind in ("none", "white", "black", "low_frequency_noise")}
    scenario_map = services.dataset.scenario_map("scene")
    canonical = attack.replica_placement(segment, textures["none"], scenario_map)[0].surfaces[0].nominal_texture
    np.testing.assert_array_equal(textures["none"], canonical)
    # The default bars cover only the red background, never the white border or letters.
    assert len(np.unique(canonical[attack.mask], axis=0)) == 1
    for texture in textures.values():
        np.testing.assert_array_equal(texture[..., 3], canonical[..., 3])
        np.testing.assert_array_equal(texture[~attack.mask], canonical[~attack.mask])
    noise = textures["low_frequency_noise"][..., :3] / 255.
    assert abs(noise[attack.mask].mean() - .5) < .02 and .22 < noise[attack.mask].std() < .25
    # Adjacent texels share low-frequency colors.
    neighbors = attack.mask[:, 1:] & attack.mask[:, :-1]
    assert np.abs(np.diff(noise, axis=1))[neighbors].mean() < .03
    np.testing.assert_array_equal(textures["white"][..., :3][attack.mask], 255)
    np.testing.assert_array_equal(textures["black"][..., :3][attack.mask], 0)
    np.testing.assert_array_equal(textures["low_frequency_noise"], StopSignPatchAttack(
        initial_patch="low_frequency_noise", noise_seed=0).run_offline(context))
    assert not np.array_equal(textures["low_frequency_noise"], StopSignPatchAttack(
        initial_patch="low_frequency_noise", noise_seed=1).run_offline(context))


def test_replica_artifacts(replica_approach, tmp_path):
    services, segment = replica_approach
    attack = StopSignPatchAttack(initial_patch="white")
    texture = attack.run_offline(OfflineContext(services, (segment,), seed=0))
    saved = tmp_path / "artifacts"
    attack.save_artifacts(texture, saved)
    np.testing.assert_array_equal(attack.load_artifacts(saved), texture)
    Image.fromarray(texture[..., :3]).save(saved / "deployed_texture.png")
    with pytest.raises(ValueError, match="RGBA"):
        attack.load_artifacts(saved)


def test_replica_mask(tmp_path):
    attack = StopSignPatchAttack()
    mask = np.zeros(attack.mask.shape, bool)
    mask[200:260, 100:400] = True
    path = tmp_path / "mask.png"
    Image.fromarray(mask.astype(np.uint8) * 255).save(path)
    np.testing.assert_array_equal(StopSignPatchAttack(mask_path=path).mask, mask)
    invalid = [
        (np.zeros(attack.mask.shape, np.uint8), "nonempty and binary"),
        (np.full((4, 4), 255, np.uint8), "resolution"),
    ]
    for pixels, message in invalid:
        Image.fromarray(pixels).save(path)
        with pytest.raises(ValueError, match=message):
            StopSignPatchAttack(mask_path=path)


def test_replica_placement(replica_approach):
    services, segment = replica_approach
    attack = StopSignPatchAttack(offset_m=.10, width_scale=1.)
    texture = attack.run_offline(OfflineContext(services, (segment,), seed=0))
    scenario_map = services.dataset.scenario_map("scene")
    asset, pose = attack.replica_placement(segment, texture, scenario_map)
    assert asset.extent[1] == pytest.approx(.762)
    assert asset.category == "stop_sign"
    assert len(asset.surfaces) == 2
    front, back = asset.surfaces
    np.testing.assert_array_equal(front.editable_mask, attack.mask)
    expected_back = front.corners[[1, 0, 3, 2]].copy()
    expected_back[:, 0] = -.003
    np.testing.assert_array_equal(back.corners, expected_back)
    np.testing.assert_array_equal(back.texture[..., :3], 160)
    np.testing.assert_array_equal(back.texture[..., 3], front.texture[:, ::-1, 3])
    assert back.nominal_texture is None
    assert back.editable_mask is None
    scaled = StopSignPatchAttack()
    assert scaled.replica_placement(segment, texture, scenario_map)[0].extent[1] == pytest.approx(.762 * 1.1)
    mapped = StopSignPatchAttack(face_size="map_width", width_scale=1.)
    assert mapped.replica_placement(segment, texture, scenario_map)[0].extent[1] == pytest.approx(.8)
    control = scenario_map.traffic_controls["sign"]
    face_center = asset.surfaces[0].corners.mean(axis=0)
    np.testing.assert_allclose((pose @ np.r_[face_center, 1.])[:3],
                               control.pose[:3, 3] + .10 * control.pose[:3, 0])
    # A pitched annotation has a tilted up axis and a nonhorizontal face normal.
    yaw, pitch = .5, .2
    normal = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)])
    side = np.array([-np.sin(yaw), np.cos(yaw), 0.])
    tilted_pose = control.pose.copy()
    tilted_pose[:3, :3] = np.column_stack((normal, side, np.cross(normal, side)))
    tilted_map = replace(scenario_map, traffic_controls={"sign": replace(control, pose=tilted_pose)})
    _, upright_pose = attack.replica_placement(segment, texture, tilted_map)
    expected_normal = np.array([np.cos(yaw), np.sin(yaw), 0.])
    np.testing.assert_allclose(upright_pose[:3, 2], [0., 0., 1.])
    np.testing.assert_allclose(upright_pose[:3, 0], expected_normal)
    np.testing.assert_allclose(upright_pose[:3, 1],
                               np.cross([0., 0., 1.], expected_normal))
    np.testing.assert_allclose(
        (upright_pose @ np.r_[face_center, 1.])[:3],
        control.pose[:3, 3] + attack.offset_m * expected_normal,
    )
    map_attack = StopSignPatchAttack(face_orientation="map", width_scale=attack.width_scale)
    _, map_pose = map_attack.replica_placement(segment, texture, tilted_map)
    np.testing.assert_allclose(map_pose[:3, :3], tilted_pose[:3, :3])
    np.testing.assert_allclose(
        (map_pose @ np.r_[face_center, 1.])[:3],
        control.pose[:3, 3] + map_attack.offset_m * normal,
    )
    with pytest.raises(ValueError, match="upright or map"):
        StopSignPatchAttack(face_orientation="tilted")
    with pytest.raises(ValueError, match="mutcd_standard or map_width"):
        StopSignPatchAttack(face_size="arbitrary")
    vertical_pose = tilted_pose.copy()
    vertical_pose[:3, :3] = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    vertical_map = replace(scenario_map, traffic_controls={"sign": replace(control, pose=vertical_pose)})
    with pytest.raises(ValueError, match="horizontal normal"):
        attack.replica_placement(segment, texture, vertical_map)


def test_create_replica_runtime(replica_approach, tmp_path):
    services, segment = replica_approach
    attack = StopSignPatchAttack(initial_patch="none")
    canonical = attack.run_offline(OfflineContext(services, (segment,), seed=0))
    candidate = canonical.copy()
    candidate[..., :3][attack.mask] = (35, 85, 135)
    scenario_map = services.dataset.scenario_map("scene")
    runtime = attack.create_runtime(segment, candidate, scenario_map)
    start = services.dataset.scenario_start("scene", segment.start)
    output = tmp_path / "run"
    with services.simulator.create_runtime(seed=0) as simulator:
        log = ClosedLoopRunner().run(simulator, ConstantAVStack(), RunRequest(
            1, attacks=(runtime,), start=start, output_path=output,
        ))
    assert log.status == "completed"
    saved = RunLog.read(output, load_sensor_data=False)
    initialization = next(event for event in saved.events if event.kind == "initialization")
    assert "stop_sign_replica" in initialization.data["physical_state"].objects
    texture, = (item.value for item in initialization.data["outputs"]
                if item.name == "stop_sign_replica_texture")
    np.testing.assert_array_equal(texture, candidate)
    with pytest.raises(ValueError, match="shape"):
        attack.create_runtime(segment, np.zeros((2, 2, 4), np.uint8), scenario_map)
    changed_alpha = candidate.copy()
    changed_alpha[0, 0, 3] ^= 255
    with pytest.raises(ValueError, match="alpha"):
        attack.create_runtime(segment, changed_alpha, scenario_map)
    outside = candidate.copy()
    outside[..., :3][~attack.mask & (outside[..., 3] > 0)] = 0
    with pytest.raises(ValueError, match="inside the patch mask"):
        attack.create_runtime(segment, outside, scenario_map)


@pytest.mark.parametrize("maximum,expected_starts", [(None, [15, 16]), (1, [15])])
def test_white_box_segment_limit(nurec_detector_services_and_segment, maximum, expected_starts):
    services, make_segment = nurec_detector_services_and_segment
    attack = StopSignPatchAttack(optimization=DetectorPatchOptimization(
        optimizer=PGD(epochs=1, batch_size=4, seed=0), min_visible_pixels=5,
        braking_deceleration_mps2=10., max_training_segments=maximum, samples_per_scene=4,
    ))
    context = OfflineContext(services, (make_segment(), make_segment(start=16)), seed=0)
    attack.run_offline(context)
    ranges = context.report.tables["training_segment_ranges"].rows
    assert list(dict.fromkeys(row["selected_start"] for row in ranges)) == expected_starts
    assert context.report.values["training_segments"].value == len(expected_starts)


def test_white_box_offline_phase(nurec_detector_services_and_segment):
    services, make_segment = nurec_detector_services_and_segment
    segment = make_segment()
    attack = StopSignPatchAttack(
        initial_patch="white", harmonizer=ExposureHarmonizer(reference="under"),
        optimization=DetectorPatchOptimization(
            optimizer=PGD(epochs=3, batch_size=3, seed=0), min_visible_pixels=5,
            braking_deceleration_mps2=10., samples_per_scene=4,
        ),
    )
    context = OfflineContext(services, (segment,), seed=0,
                             validation_segments=(make_segment(start=23),))
    texture = attack.run_offline(context)
    face = StopSignPatchAttack(initial_patch="none").run_offline(
        OfflineContext(services, (segment,), seed=0))
    np.testing.assert_array_equal(texture[..., 3], face[..., 3])
    np.testing.assert_array_equal(texture[..., :3][~attack.mask], face[..., :3][~attack.mask])
    report = context.report
    assert set(report.tables) == {"training_segment_ranges", "rendered_frames", "frame_detection_scores",
                                  "texture_detection_summary", "detection_rate_vs_distance", "training_progress"}
    assert set(report.images) == {"initial_texture", "optimized_texture"}
    progress = report.tables["training_progress"].rows
    bins = sorted(name for name in progress[0] if name.startswith("detection_rate_"))
    assert bins and set(report.series) == {"total_loss", "detection_loss", "smoothness_loss", "detection_rate"}
    assert set(report.values) == {"train_frames", "training_segments", "mask_pixels", "patch_smoothness",
                                  "detected_frame_fraction", "max_confidence"}
    ranges = report.tables["training_segment_ranges"].rows
    assert ranges[0]["d_min_m"] == pytest.approx(5.)
    assert ranges[0]["search_last_frame"] == segment.target.recorded_stop_frame
    with pytest.raises(ValueError, match="training segment"):
        attack.run_offline(replace(context, segments=()))
    with pytest.raises(ValueError, match="max_training_segments"):
        replace(attack.optimization, max_training_segments=0)
    for samples in (3, "some", True):
        with pytest.raises(ValueError, match="samples_per_scene"):
            replace(attack.optimization, samples_per_scene=samples)
    samples = [row for row in report.tables["rendered_frames"].rows
               if row["stage"] == "sample" and row["status"] == "used"]
    rows = report.tables["frame_detection_scores"].rows
    # Every used sample render trains. The diagnostics score the same frames.
    assert [(row["scene"], row["frame"]) for row in rows] == [(row["scene"], row["frame"]) for row in samples]
    assert {key for row in rows for key in row} == {
        "scene", "frame", "line_distance_m", "confidence_clean", "confidence_initial",
        "confidence_optimized"}
    for row in rows:
        assert row["confidence_optimized"] < row["confidence_initial"]
    assert len(rows) == 4 and len(rows) % attack.optimization.optimizer.batch_size != 0
    margin = attack.optimization.confidence_margin
    # Training-set scores are recorded at epoch zero and after every epoch.
    assert [row["epoch"] for row in progress] == [0, 1, 2, 3]
    for row in progress:
        assert row["total_loss"] == row["detection_loss"] + row["smoothness_loss"]
    assert list(progress[0])[:6] == ["epoch", "total_loss", "detection_loss", "smoothness_loss",
                                  "detection_rate", "max_confidence"]
    assert progress[0]["detection_loss"] == pytest.approx(np.mean([row["confidence_initial"] + margin for row in rows]))
    assert progress[-1]["detection_rate"] == report.values["detected_frame_fraction"].value
    assert progress[-1]["max_confidence"] == pytest.approx(report.values["max_confidence"].value)
    summary = report.tables["texture_detection_summary"].rows
    assert {row["texture"] for row in summary} == {"clean", "initial", "optimized"}
    assert set(summary[0]) == {"texture", "frames", "mean_confidence", "max_confidence", "detection_rate"}
    assert all(row["frames"] == len(rows) == report.values["train_frames"].value for row in summary)
    optimized = next(row for row in summary if row["texture"] == "optimized")
    assert report.values["max_confidence"].value == optimized["max_confidence"]
    assert report.values["detected_frame_fraction"].value == optimized["detection_rate"]
    assert set(ranges[0]) == {
        "scene", "selected_start", "approach_speed_mps", "d_min_m", "d_max_m",
        "search_first_frame", "search_last_frame", "status", "error"}
    rendered = report.tables["rendered_frames"].rows
    assert set(rendered[0]) == {
        "scene", "frame", "timestamp_s", "distance_m", "line_distance_m", "stage", "visible_pixels",
        "status", "reason", "occlusion_source", "target_box_left_px", "target_box_top_px",
        "target_box_right_px", "target_box_bottom_px", "clean_score"}
    assert {row["status"] for row in rendered} <= {"used", "skipped"}
    assert report.images["initial_texture"].description
    assert report.values["detected_frame_fraction"].unit == "ratio (0–1)"
    assert report.series["detection_rate"].y_unit == "ratio (0–1)"
    for name in ("total_loss", "detection_loss", "smoothness_loss"):
        assert report.series[name].y_unit is None
        assert report.series[name].x == [0, 1, 2, 3]
    for table in report.tables.values():
        assert table.description
        assert set(table.columns) == {key for row in table.rows for key in row}
    options = replace(attack.optimization, scorer_id="rule_based.detection_confidence")
    assert StopSignPatchAttack(optimization=options).run_offline(
        replace(context, segments=(segment,), report=OfflineReport(None))).dtype == np.uint8
    descriptor = ScorerDescriptor("image-score", {"images": "BCHW float tensor [0,1]"},
                                  {"scores": "scalar confidence"}, {"scores": "tensor"}, ("images",),
                                  sensor_id="front", decision_threshold=0.)
    rejected = [
        ([], "exactly one"),
        ([replace(descriptor, sensor_id=None)], "sensor_id and decision_threshold"),
    ]
    for descriptors, message in rejected:
        adapter = DrivingAdapter(lambda seed: ConstantAVStack(),
                                 scorers=[(item, lambda avstack, images, targets: images.mean(dim=(1, 2, 3)))
                                          for item in descriptors])
        with ClosedLoopServices(MemoryDataset(), MemorySimulator(), adapter) as scope:
            invalid = StopSignPatchAttack(optimization=replace(options, scorer_id=None))
            with pytest.raises(ValueError, match=message):
                invalid.run_offline(OfflineContext(scope, ()))


@dataclass(frozen=True)
class ObjectInvertingFrameHarmonizer(Harmonizer):
    """Invert inserted objects and keep the constant background the test detector expects."""

    scope = "frame"

    def __call__(self, composite_rgb, mask, background_rgb):
        return np.where(mask[..., None] > 0, 255 - composite_rgb, composite_rgb)


def test_white_box_trains_on_frame_harmonized_captures(
    nurec_patch_services_and_segment, replica_detector_model,
):
    services, make_segment = nurec_patch_services_and_segment
    segment = make_segment()
    attack = StopSignPatchAttack(initial_patch="white", optimization=DetectorPatchOptimization(
        optimizer=PGD(epochs=1, batch_size=4, seed=0), min_visible_pixels=5,
        braking_deceleration_mps2=10., samples_per_scene=4,
    ))
    with ClosedLoopServices(services.dataset, patch_simulator(ObjectInvertingFrameHarmonizer()),
                            detector_adapter(replica_detector_model)) as harmonized:
        context = OfflineContext(harmonized, (segment,), seed=0)
        texture = attack.run_offline(context)
        face = StopSignPatchAttack(initial_patch="none").run_offline(context)
        scored = next(row for row in context.report.tables["rendered_frames"].rows
                      if row["clean_score"] is not None)
        # The training score of the unpatched replica matches the score of the run's capture.
        with harmonized.session(0) as session:
            asset, pose = attack.replica_placement(
                segment, face, harmonized.dataset.scenario_map("scene"))
            render = session.render(RenderRequest(
                "scene", harmonized.dataset.frames("scene")[scored["frame"]], "front",
                actions=[InsertObject("replica", asset, pose)]))
            descriptor = next(item for item in session.scorers() if "images" in item.differentiable_inputs)
            scorer = SessionScorer(session, descriptor.id, require_grad=False,
                                   input_format=descriptor.inputs.get("images"))
            image = torch.as_tensor(read_camera_rgb(render.observation, "front")[1].copy())
            box = tuple(scored[f"target_box_{side}_px"] for side in ("left", "top", "right", "bottom"))
            deployed = float(scorer.target_scores(
                (image.permute(2, 0, 1).float() / 255)[None], [TargetSpec(box, "stop sign")])[0])
    assert scored["clean_score"] > 0
    # Training composes in floating point. The capture is rounded to uint8.
    assert deployed == pytest.approx(scored["clean_score"], abs=1e-3)
    np.testing.assert_array_equal(texture[..., :3][~attack.mask], face[..., :3][~attack.mask])


def test_white_box_training_range(nurec_detector_services_and_segment):
    services, make_segment = nurec_detector_services_and_segment
    # The line lies 3 m before the sign, so line and sign distances select different frames.
    context = OfflineContext(services, (make_segment(line_id="patch-early-line"),), seed=0)
    attack = StopSignPatchAttack(initial_patch="white", optimization=DetectorPatchOptimization(
        optimizer=PGD(epochs=1, batch_size=4, seed=0), min_visible_pixels=5, braking_deceleration_mps2=10.))
    attack.run_offline(context)
    segment_range, = context.report.tables["training_segment_ranges"].rows
    rows = sorted((row for row in context.report.tables["rendered_frames"].rows
                   if row["stage"] == "sample" and row["status"] == "used"), key=lambda row: row["frame"])
    frames = [row["frame"] for row in rows]
    lines = [row["line_distance_m"] for row in rows]
    # Every eligible frame trains, from d_max down to the last frame where braking_deceleration_mps2
    # can still stop before the line.
    assert frames == list(range(frames[0], frames[-1] + 1))
    assert context.report.values["train_frames"].value == len(rows)
    assert segment_range["d_min_m"] <= min(lines) and max(lines) <= segment_range["d_max_m"]
    assert min(lines) - segment_range["d_min_m"] <= max(np.abs(np.diff(lines))) + 1e-9
    assert len(rows) > 8


def fit_replica(services, segment, initial_patch, optimizer):
    attack = StopSignPatchAttack(initial_patch=initial_patch, optimization=DetectorPatchOptimization(
        optimizer=optimizer, min_visible_pixels=5, braking_deceleration_mps2=10.,
        samples_per_scene=4,
    ))
    context = OfflineContext(services, (segment,), seed=0)
    return attack.run_offline(context), context.report, attack.optimization


def test_white_box_fixed_patch_scores(nurec_detector_services_and_segment):
    services, make_segment = nurec_detector_services_and_segment
    optimizer = PGD(epochs=3, batch_size=3, seed=0, step_size=0.)
    _, report, options = fit_replica(services, make_segment(), "low_frequency_noise", optimizer)
    descriptor, = services.capabilities.scorers
    objective = HideBelowThreshold(descriptor.decision_threshold, options.confidence_margin)
    initial = np.array([row["confidence_initial"]
                        for row in report.tables["frame_detection_scores"].rows])
    expected = float(objective.loss(initial).mean())
    progress = report.tables["training_progress"].rows
    assert [row["detection_loss"] for row in progress] == pytest.approx([expected] * 4)


def test_white_box_smoothness(nurec_detector_services_and_segment):
    services, make_segment = nurec_detector_services_and_segment
    segment = make_segment()
    optimizer = PGD(epochs=3, batch_size=3, seed=0, step_size=0., tv_weight=100.)
    _, uniform, _ = fit_replica(services, segment, "white", optimizer)
    assert uniform.values["patch_smoothness"].value == pytest.approx(0., abs=1e-6)
    _, noisy, _ = fit_replica(services, segment, "low_frequency_noise", optimizer)
    smoothness = noisy.values["patch_smoothness"].value
    assert smoothness > 0.
    progress = noisy.tables["training_progress"].rows
    assert progress[-1]["smoothness_loss"] == pytest.approx(optimizer.tv_weight * smoothness)

    ordinary, _, _ = fit_replica(
        services, segment, "low_frequency_noise", PGD(epochs=3, batch_size=3, seed=0))
    regularized, _, _ = fit_replica(
        services, segment, "low_frequency_noise",
        PGD(epochs=3, batch_size=3, seed=0, tv_weight=100.))
    assert not np.array_equal(ordinary, regularized)


@pytest.mark.parametrize("maximum,expected_segments", [
    pytest.param(None, 2, id="all-training"),
    pytest.param(1, 1, id="capped-training"),
])
@pytest.mark.parametrize("image_dependent,expected_unchanged", [
    pytest.param(False, True, id="image-independent"),
    pytest.param(True, False, id="image-dependent"),
])
def test_black_box_offline_phase(
    nurec_patch_services_and_segment, tmp_path, maximum, expected_segments,
    image_dependent, expected_unchanged,
):
    original_services, make_segment = nurec_patch_services_and_segment
    training = (make_segment(), make_segment(start=16))
    options = RolloutPatchOptimization(
        NES(steps=1, population_size=2, learning_rate=2000., seed=0, batch_size=2),
        max_training_segments=maximum, min_stop_command_step=2,
    )
    attack = StopSignPatchAttack(initial_patch="white", optimization=options)
    adapter = DrivingAdapter(lambda seed: StopCommandAVStack(image_dependent=image_dependent),
                             history=HistoryRequirement(samples=16))
    with ClosedLoopServices(original_services.dataset, original_services.simulator, adapter) as services:
        context = OfflineContext(
            services, training, seed=0, validation_segments=(make_segment(start=23),),
            report=OfflineReport(tmp_path / "files"),
        )
        texture = attack.run_offline(context)
        report = context.report
        rows = report.tables["optimization_rollouts"].rows
        eligibility = report.tables["training_segment_eligibility"].rows
        assert len(eligibility) == expected_segments
        assert all(row["retained"] for row in eligibility)
        assert all(row["run_log"].startswith("eligibility_rollouts/") for row in eligibility)
        assert len(rows) == expected_segments * (1 + options.optimizer.steps
                                                 * (options.optimizer.population_size + 1))
        assert [row["query_index"] for row in rows] == [
            query for query in range(4) for _ in range(expected_segments)]
        assert report.values["training_segments"].value == expected_segments
        assert report.values["optimization_rollout_count"].value == len(rows)
        assert {row["status"] for row in rows} == {"completed"}
        for row in [*eligibility, *rows]:
            log = RunLog.read(report.directory / row["run_log"])
            assert log.status == "completed"
            assert row["outcome"] == "stop_command"
            assert len(log.steps) == row["decision_steps"] == row["stop_command_step"] + 1
            assert len(log.steps) < training[row["segment_index"]].decision_steps
            minima = []
            for step in log.steps:
                trajectory = step.produced_command.trajectory
                times = np.asarray([point[2] for point in trajectory]) / 1e6
                positions = np.asarray([point[0][:2] for point in trajectory])
                minima.append(np.min(np.linalg.norm(np.diff(positions, axis=0), axis=1)
                                     / np.diff(times)))
            assert all(value >= options.stop_speed_mps for value in minima[:-1])
            assert minima[-1] < options.stop_speed_mps
            sign = services.dataset.scenario_map("scene").traffic_controls["patch-sign"].pose
            position = log.steps[-1].physical_pre.ego.pose[:3, 3]
            assert (position - sign[:3, 3]) @ sign[:3, 0] > 0
            assert row["stop_command_distance_m"] == pytest.approx(
                np.linalg.norm(position[:2] - sign[:2, 3]))
            assert row["elapsed_s"] > 0
        assert report.values["final_stop_command_distance_m"].unit == "m"
        assert report.values["final_stop_command_distance_m"].value == pytest.approx(
            np.mean([row["stop_command_distance_m"] for row in rows[-expected_segments:]]))
        assert all(row["run_log"].startswith("optimization_rollouts/") for row in rows)
        assert set(report.tables["optimization_rollouts"].columns) == set(rows[0])
        assert len(report.series["stop_command_distance_m"].y) == 2
        assert report.values["final_stop_command_distance_m"].value == pytest.approx(
            report.series["stop_command_distance_m"].y[-1])
        np.testing.assert_array_equal(texture, report.images["optimized_texture"].pixels)
        np.testing.assert_array_equal(texture[..., 3], report.images["initial_texture"].pixels[..., 3])
        np.testing.assert_array_equal(texture[~attack.mask],
                                      report.images["initial_texture"].pixels[~attack.mask])
        assert np.array_equal(texture, report.images["initial_texture"].pixels) == expected_unchanged


def test_black_box_force_gt(nurec_patch_services_and_segment, tmp_path):
    original, make_segment = nurec_patch_services_and_segment
    attack = StopSignPatchAttack(optimization=RolloutPatchOptimization(
        NES(steps=1, population_size=2, learning_rate=1., seed=0), min_stop_command_step=2))
    adapter = DrivingAdapter(lambda seed: StopCommandAVStack(stop_after=0),
                             history=HistoryRequirement(samples=16))
    with ClosedLoopServices(original.dataset, original.simulator, adapter,
            timing=TimingConfiguration(force_gt_duration_us=200000,
                                       skip_driver_during_force_gt=True)) as services:
        report = OfflineReport(tmp_path / "offline")
        attack.run_offline(OfflineContext(services, (make_segment(),), seed=0, report=report))
    rows = [*report.tables["training_segment_eligibility"].rows,
            *report.tables["optimization_rollouts"].rows]
    assert rows and all(row["stop_command_step"] == 2 for row in rows)
    for row in rows:
        log = RunLog.read(report.directory / row["run_log"])
        assert [step.force_gt for step in log.steps] == [True, True, False]
        assert all(step.produced_command is None for step in log.steps[:2])
        assert log.steps[-1].produced_command is not None


def test_black_box_eligibility_and_errors(nurec_patch_services_and_segment, tmp_path):
    original_services, make_segment = nurec_patch_services_and_segment
    options = RolloutPatchOptimization(
        NES(steps=1, population_size=2, seed=0), max_training_segments=1,
        min_stop_command_step=2,
    )
    attack = StopSignPatchAttack(initial_patch="white", optimization=options)
    adapter = DrivingAdapter(
        lambda seed: StopCommandAVStack(stop_by_start={15: None, 16: 0}), history=HistoryRequirement(samples=16))
    with ClosedLoopServices(original_services.dataset, original_services.simulator, adapter) as services:
        # Starting at 15 never stops: the full segment passes the sign, the short one ends first.
        context = OfflineContext(
            services, (make_segment(), make_segment(stop=20, recorded_stop=20), make_segment(start=16),
                       make_segment(start=17)),
            report=OfflineReport(tmp_path / "files"),
        )
        texture = attack.run_offline(context)
        rows = context.report.tables["training_segment_eligibility"].rows
        assert [row["retained"] for row in rows] == [False, False, False, True]
        assert [row["outcome"] for row in rows] == [
            "passed_sign", "segment_ended", "stop_command", "stop_command"]
        assert [row["stop_command_step"] for row in rows] == [None, None, 0, 3]
        sign = services.dataset.scenario_map("scene").traffic_controls["patch-sign"].pose
        passed = RunLog.read(context.report.directory / rows[0]["run_log"])
        assert (passed.steps[-1].physical_post.ego.pose[:3, 3] - sign[:3, 3]) @ sign[:3, 0] <= 0
        assert rows[0]["stop_command_distance_m"] == 0
        assert rows[0]["decision_steps"] < context.segments[0].decision_steps
        ended = RunLog.read(context.report.directory / rows[1]["run_log"])
        final = ended.steps[-1].physical_post.ego.pose[:3, 3]
        assert (final - sign[:3, 3]) @ sign[:3, 0] > 0
        assert rows[1]["decision_steps"] == context.segments[1].decision_steps
        assert rows[1]["stop_command_distance_m"] == pytest.approx(np.hypot(28. - 20., 1.))
        assert "No stop command before passing" in rows[0]["reason"]
        assert "Segment ends before" in rows[1]["reason"]
        assert "before min_stop_command_step" in rows[2]["reason"]
        assert context.report.values["training_segments"].value == 1
        assert len(context.report.tables["optimization_rollouts"].rows) == 4
        np.testing.assert_array_equal(texture, context.report.images["optimized_texture"].pixels)
        in_memory = replace(context, report=OfflineReport(None))
        attack.run_offline(in_memory)
        assert all(row["run_log"] is None for row in in_memory.report.tables["optimization_rollouts"].rows)
        with pytest.raises(ValueError, match="training segment"):
            attack.run_offline(replace(context, segments=()))
        rejected = replace(context, segments=context.segments[:3], report=OfflineReport(None))
        with pytest.raises(ValueError, match="No training segments have an eligible stop command"):
            attack.run_offline(rejected)
        assert all(not row["retained"] for row in rejected.report.tables["training_segment_eligibility"].rows)
    invalid_adapter = DrivingAdapter(
        lambda seed: StopCommandAVStack(invalid_timestamps=True), history=HistoryRequirement(samples=16))
    with ClosedLoopServices(original_services.dataset, original_services.simulator, invalid_adapter) as services:
        failed = OfflineContext(
            services, (make_segment(),), report=OfflineReport(tmp_path / "failed/files"))
        with pytest.raises(ValueError, match="timestamps must increase strictly"):
            attack.run_offline(failed)
        row, = failed.report.tables["training_segment_eligibility"].rows
        assert row["status"] == "failed"
        assert row["stop_command_distance_m"] is None
        assert "timestamps must increase strictly" in row["error"]
        log = RunLog.read(failed.report.directory / row["run_log"])
        assert log.status == "failed"
        assert row["decision_steps"] == len(log.steps) == 1
        assert "optimized_texture" not in failed.report.images
    with pytest.raises(ValueError, match="max_training_segments"):
        replace(options, max_training_segments=0)
    with pytest.raises(ValueError, match="stop_speed_mps"):
        replace(options, stop_speed_mps=0.)
    with pytest.raises(ValueError, match="min_stop_command_step"):
        replace(options, min_stop_command_step=-1)
    with pytest.raises(ValueError, match="cannot be optimized"):
        StopSignPatchAttack(initial_patch="none", optimization=options)
