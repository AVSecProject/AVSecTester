"""Camera observations and learned-model boundaries shared by driving-system tests."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from avsectester.closed_loop.simulators.ego_dynamics import PlanarEgoState
from avsectester.data_types import DeliveredAcquisition, Observation, TimedStateEstimate
from tests import fakes


@pytest.fixture
def alpamayo_model_boundary(monkeypatch):
    base = pytest.importorskip("alpasim_driver.models.base")
    pytest.importorskip("alpasim_grpc.v0.egodriver_pb2")
    pytest.importorskip("alpasim_driver.navigation")
    return fakes.alpamayo_model_boundary(base, monkeypatch)


@pytest.fixture
def camera_detector_boundary(monkeypatch):
    pytest.importorskip("avstack.config")
    api = pytest.importorskip("mmdet.apis")
    return fakes.camera_detector_boundary(api, monkeypatch)


@pytest.fixture
def camera_observation():
    return lambda: Observation(0., 0, {"front": np.zeros((32, 32, 3), np.uint8)})


def synthetic_policy_observations(count=16, start_time=-1.5, time_step=.1, speed=4.,
                                  acceleration=0., yaw=0., route=None):
    """A small synthetic recording supplied to policy tests as actual observed history."""
    observations = []
    for index in range(count):
        elapsed = index * time_step
        time = start_time + elapsed
        distance = speed * elapsed + .5 * acceleration * elapsed ** 2
        state = PlanarEgoState(x=distance * float(np.cos(yaw)), y=distance * float(np.sin(yaw)),
                        yaw=yaw, speed=speed + acceleration * elapsed, t=time,
                        acceleration=acceleration)
        observations.append(Observation(
            time, index, {"front": np.full((4, 6, 3), index, np.uint8)},
            vehicle_state=state, ego_speed=state.speed, route=deepcopy(route)))
    # The first policy decision receives all recorded context in one incremental delivery.
    origin = min(15, len(observations) - 1)
    initial = observations[origin]
    states = tuple(TimedStateEstimate(round(item.t * 1e6), item.t,
                    item.vehicle_state, item.ego_speed) for item in observations[:origin + 1])
    samples = tuple(DeliveredAcquisition(state.time_us, item.t, item.frame,
                   item.sensor_data["front"], item.calibration.get("front"), state,
                   item.frame - origin) for item, state in zip(observations[:origin + 1], states))
    observations[origin] = replace(initial, deliveries={"front": samples}, state_estimates=states)
    return tuple(observations)


@pytest.fixture
def alpamayo_observations():
    return synthetic_policy_observations


@pytest.fixture
def policy_observation(alpamayo_observations):
    return lambda: alpamayo_observations()[-1]


@pytest.fixture
def openpilot_model():
    """Openpilot vision and policy modules in place of the prepared TorchScript files."""
    torch = pytest.importorskip("torch")
    from avsectester.closed_loop.avstacks.implemented.openpilot import OpenpilotModel

    class Vision(torch.nn.Module):
        """Return a hidden state equal to the mean luma of the current road image."""

        def forward(self, img, big):
            value = img[0, 6:10].mean()
            return torch.cat((torch.zeros(1064), value.expand(512), torch.zeros(10)))[None]

    class Policy(torch.nn.Module):
        """Record each feature buffer and plan from the sum of its first feature values."""

        def __init__(self):
            super().__init__()
            self.buffers = []

        def forward(self, desire, traffic, feats):
            self.buffers.append(feats[0, :, 0].detach().clone())
            return torch.zeros(1, 1000) + feats[:, :, 0].sum(dim=1, keepdim=True)

    return OpenpilotModel(None, vision=Vision(), policy=Policy())


@pytest.fixture
def openpilot_calibration():
    from avsectester.geometry import CameraCalibration, FThetaCamera
    from avsectester.geometry.cameras import BODY_FROM_OPTICAL

    def calibration(windshield=None):
        lens = FThetaCamera(32., 32., (0., 40.), 64, 64, pixeldist_to_angle=(0., 1 / 40.),
                            windshield=windshield)
        return CameraCalibration(lens, BODY_FROM_OPTICAL)

    return calibration


@pytest.fixture
def openpilot_observation(openpilot_calibration):
    camera, calibration = "camera_front_wide_120fov", openpilot_calibration()

    def observation(last_frame=50, *, first_frame=0, skip=None):
        """Deliver uniform frames whose pixel value is the frame number, 0.1 seconds apart."""
        samples = []
        for frame in range(first_frame, last_frame + 1):
            if frame == skip:
                continue
            time_us = frame * 100_000
            state = TimedStateEstimate(time_us, frame / 10, None, 6.)
            image = np.full((64, 64, 3), frame, dtype=np.uint8)
            samples.append(DeliveredAcquisition(
                time_us, frame / 10, frame, image, calibration, state))
        return Observation(t=last_frame / 10, frame=last_frame,
                           sensor_data={camera: samples[-1].data},
                           calibration={camera: calibration}, ego_speed=6.,
                           deliveries={camera: tuple(samples)})

    return observation


@pytest.fixture
def rule_based_detector_model():
    stop = [0.] * 80
    stop[11] = 1.
    car = [0.] * 80
    car[2] = 1.
    return fakes.yolox_detection_model([
        [50., 40., 4., 4., .9, *stop],
        [10., 20., 4., 4., .95, *car],
    ])


@pytest.fixture
def rule_based_observation():
    from avsectester.geometry import CameraCalibration, PinholeCamera
    from avsectester.geometry.cameras import BODY_FROM_OPTICAL

    return lambda: Observation(
        0., 0, {"front": np.full((80, 100, 3), 30, np.uint8)},
        {"front": CameraCalibration(PinholeCamera(
            np.array([[100., 0., 50.], [0., 100., 40.], [0., 0., 1.]]), 100, 80),
            BODY_FROM_OPTICAL)},
        PlanarEgoState(speed=10.), 10.,
    )


@pytest.fixture
def rule_based_detector(rule_based_detector_model):
    from avsectester.closed_loop.avstacks.implemented.rule_based import YOLOXDetector

    return YOLOXDetector("synthetic-local-weights", device="cpu", model=rule_based_detector_model)
