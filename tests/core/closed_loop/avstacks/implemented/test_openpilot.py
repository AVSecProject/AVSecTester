"""Openpilot camera, timing and differentiable plan behavior."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from avsectester.closed_loop.avstacks.implemented.openpilot import (
    OpenpilotAVStack, OpenpilotModel, openpilot_driving_adapter,
)
from avsectester.closed_loop.avstacks.implemented.openpilot.camera import sampling_grid
from avsectester.closed_loop.avstacks.implemented.openpilot.scoring import (
    OPENPILOT_PLAN_SCORER_ID, OpenpilotImageEdit, openpilot_plan_target,
)
from avsectester.data_types import (
    DeliveredAcquisition, Observation, TimedStateEstimate,
)
from avsectester.geometry import (
    CameraCalibration, FThetaCamera, PinholeCamera, WindshieldDistortion,
)


_CAMERA = "camera_front_wide_120fov"
_OPTICAL_TO_RIG = np.array([
    [0., 0., 1., 0.],
    [-1., 0., 0., 0.],
    [0., -1., 0., 0.],
    [0., 0., 0., 1.],
])


def _calibration(windshield=None):
    lens = FThetaCamera(
        32., 32., (0., 40.), 64, 64,
        pixeldist_to_angle=(0., 1 / 40.),
        windshield=windshield,
    )
    return CameraCalibration(lens, _OPTICAL_TO_RIG)


_SCENE_CALIBRATION = _calibration()


def _observation(last_frame: int, *, first_frame: int = 0, skip: int | None = None) -> Observation:
    """Deliver uniform frames whose pixel value is the frame number, 0.1 seconds apart."""
    samples = []
    for frame in range(first_frame, last_frame + 1):
        if frame == skip:
            continue
        time_us = frame * 100_000
        state = TimedStateEstimate(time_us, frame / 10, None, 6.0)
        image = np.full((64, 64, 3), frame, dtype=np.uint8)
        samples.append(DeliveredAcquisition(
            time_us, frame / 10, frame, image, _SCENE_CALIBRATION, state,
        ))
    return Observation(
        t=last_frame / 10,
        frame=last_frame,
        sensor_data={_CAMERA: samples[-1].data},
        calibration={_CAMERA: _SCENE_CALIBRATION},
        ego_speed=6.0,
        deliveries={_CAMERA: tuple(samples)},
    )


class _Vision(torch.nn.Module):
    """Return a hidden state equal to the mean luma of the current road image."""

    def forward(self, img, big):
        value = img[0, 6:10].mean()
        return torch.cat((torch.zeros(1064), value.expand(512), torch.zeros(10)))[None]


class _Policy(torch.nn.Module):
    """Record each feature buffer and plan from the sum of its first feature values."""

    def __init__(self) -> None:
        super().__init__()
        self.buffers: list[torch.Tensor] = []

    def forward(self, desire, traffic, feats):
        self.buffers.append(feats[0, :, 0].detach().clone())
        return torch.zeros(1, 1000) + feats[:, :, 0].sum(dim=1, keepdim=True)


def _frame_number(luma: torch.Tensor) -> int:
    """Invert the BT.601 luma of a uniform gray frame to its frame number."""
    return round(((float(luma) - 16) * 128 - 64) / 111)


def _stack() -> tuple[OpenpilotAVStack, _Policy]:
    policy = _Policy()
    model = OpenpilotModel(None, vision=_Vision(), policy=policy)
    return OpenpilotAVStack(model=model), policy


def test_openpilot_camera_uses_lens_windshield_and_mounting() -> None:
    destination = PinholeCamera(np.array([[8., 0., 4.5],
                                          [0., 8., 4.5],
                                          [0., 0., 1.]]), 9, 9)
    grid = sampling_grid(_calibration(), destination)
    assert np.allclose(grid[4, 4], (0., 0.), atol=1e-6)
    expected_u = 32 + 40 * math.atan(1 / 8)
    expected_x = 2 * (expected_u - .5) / 63 - 1
    assert grid[4, 5, 0] == pytest.approx(expected_x, abs=1e-5)
    shifted = WindshieldDistortion(
        (0.02, 1., 0.), (0., 0., 1.),
        (-0.02, 1., 0.), (0., 0., 1.),
    )
    shifted_grid = sampling_grid(_calibration(shifted), destination)
    assert shifted_grid[4, 4, 0] > grid[4, 4, 0]
    rotated = _OPTICAL_TO_RIG.copy()
    angle = .1
    yaw = np.array([[math.cos(angle), -math.sin(angle), 0.],
                    [math.sin(angle), math.cos(angle), 0.],
                    [0., 0., 1.]])
    rotated[:3, :3] = yaw @ rotated[:3, :3]
    mounted = CameraCalibration(_calibration().camera, rotated)
    assert not np.allclose(sampling_grid(mounted, destination), grid)


def test_openpilot_feature_history_follows_each_decision_time() -> None:
    assert OpenpilotAVStack.required_history({}).duration_us == 5_000_000
    assert OpenpilotAVStack.required_history({}).samples == 51
    stack, policy = _stack()
    stack.reset(_observation(50))
    control = stack(_observation(50))
    assert len(control.trajectory) == 33
    log = stack.component_log()
    assert log["selected_image_times_us"] == tuple(range(0, 5_000_001, 200_000))
    assert log["feature_history"].shape == (24, 512)
    stack(_observation(51, first_frame=51))
    stack.ingest(_observation(52, first_frame=52))
    stack.ingest(_observation(53, first_frame=53))
    stack(_observation(54, first_frame=54))
    frames = [[_frame_number(value) for value in buffer] for buffer in policy.buffers]
    # Each decision uses its own image and the features 0.2 seconds apart before it.
    assert frames == [
        list(range(2, 51, 2)), list(range(3, 52, 2)), list(range(6, 55, 2)),
    ]


def test_openpilot_reset_requires_the_full_recorded_context() -> None:
    stack, _ = _stack()
    with pytest.raises(ValueError, match="missing 1 historical camera frames"):
        stack.reset(_observation(50, skip=20))


def test_openpilot_scorer_rebuilds_first_decision_and_backpropagates() -> None:
    stack, policy = _stack()
    observation = _observation(50)
    stack.reset(observation)
    stack(observation)
    target = openpilot_plan_target(observation, stack.component_log(), _CAMERA)
    assert target.selected_images[0].capture_time_s == -5.0
    assert target.selected_images[-1].image_index == 25
    assert target.gradient_image_indices == (24, 25)
    adapter = openpilot_driving_adapter(lambda seed: stack)
    descriptor, score = adapter.scorer_bindings[OPENPILOT_PLAN_SCORER_ID]
    assert descriptor.output_shape == (33, 3)
    clean = score(stack, ((),), (target,))
    assert torch.allclose(clean, policy.buffers[0].sum().expand(1, 33, 3))

    def edit(index: int, change: torch.Tensor) -> OpenpilotImageEdit:
        image = torch.as_tensor(target.selected_images[index].image_hwc)
        baseline = image.permute(2, 0, 1).float() / 255
        return OpenpilotImageEdit(index, baseline + change, baseline)

    recent = torch.tensor(.01, requires_grad=True)
    older = torch.tensor(.01, requires_grad=True)
    result = score(stack, ((edit(25, recent), edit(10, older)),), (target,))
    assert result.shape == (1, 33, 3)
    # The older edit changes the forward plan but carries no gradient.
    with torch.no_grad():
        recent_only = score(stack, ((edit(25, recent),),), (target,))
    assert float(result[0, 0, 0]) > float(recent_only[0, 0, 0])
    result.sum().backward()
    assert recent.grad is not None and recent.grad > 0
    assert older.grad is None
    assert stack.component_log()["decision_index"] == 0
