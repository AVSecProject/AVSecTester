"""Autoware's motion predictor: map and vehicle inputs, world coordinates and gradients."""

import numpy as np
import pytest
import torch

from avsectester.closed_loop.avstacks.implemented.autoware_simpl import (
    AUTOWARE_SIMPL_SCORER_ID, AutowareSIMPL, autoware_simpl_driving_adapter,
)
from avsectester.closed_loop.avstacks.motion_prediction import ObservedActor, PredictionTarget
from tests.fakes import ConstantAVStack


class ForwardModel(torch.nn.Module):
    """Predict every vehicle straight ahead at the length of its last observed move."""

    def forward(self, agents, lanes, encoding):
        assert agents.shape == (50, 12, 8) and lanes.shape == (300, 10, 4)
        assert encoding.shape == (350, 350, 5)
        self.received = agents.detach(), lanes.detach(), encoding.detach()
        steps = torch.arange(1, 81, dtype=agents.dtype)
        ahead = agents[:, 0, -1, None, None] * steps
        states = torch.stack((ahead, torch.zeros_like(ahead), ahead * 0, ahead * 0), dim=-1)
        return torch.full((50, 6), 1 / 6), states.expand(-1, 6, -1, -1)


@pytest.fixture
def map_path(tmp_path):
    along = np.linspace(-40., 40., 20)
    near = np.stack([np.stack([along, np.full(20, y)], axis=1) for y in (0., 3.5)])
    path = tmp_path / "map.npy"
    np.save(path, np.concatenate([near, near + 1000.]))
    return path


def history(x, y, yaw, speed):
    times = .1 * np.arange(-7, 1)
    heading = np.array([np.cos(yaw), np.sin(yaw)])
    states = np.empty((8, 5))
    states[:, :2] = [x, y] + speed * times[:, None] * heading
    states[:, 2], states[:, 3:] = yaw, speed * heading
    return states


def test_predicts_in_world_coordinates(map_path):
    model = ForwardModel()
    predictor = AutowareSIMPL("unused.pt", map_path, "cpu", model)
    states = torch.tensor(np.stack([history(10., 3.5, np.pi / 2, 5.), history(10., 3.5, 0., 5.)]),
                          requires_grad=True)
    closer = ObservedActor(history(2., 0., 0., 3.), "pedestrian")
    targets = [PredictionTarget(np.zeros(3), (closer,)), PredictionTarget(np.zeros(3))]
    paths = predictor.paths(states, targets)
    assert paths.positions.shape == (2, 6, 80, 2) and paths.requires_grad
    np.testing.assert_allclose(paths.positions[0, 0, 9].detach(), [10., 8.5], atol=1e-5)
    np.testing.assert_allclose(paths.positions[1, 0, 9].detach(), [15., 3.5], atol=1e-5)
    paths.positions[1, :, -1, 0].sum().backward()
    assert states.grad[1].abs().sum() > 0 and states.grad[0].abs().sum() == 0


def test_no_call_fuses_the_model(map_path):
    """A graph fused by a single scene would fail in the next batch."""
    fused = []

    class Recorder(ForwardModel):
        def forward(self, *inputs):
            fused.append(torch._C._get_graph_executor_optimize())
            return super().forward(*inputs)

    predictor = AutowareSIMPL("unused.pt", map_path, "cpu", Recorder())
    state, target = torch.tensor(history(10., 3.5, 0., 5.)), PredictionTarget(np.zeros(3))
    for count in (1, 2):
        predictor.paths(torch.stack([state] * count), [target] * count)
    assert fused and not any(fused)


def test_model_inputs(map_path):
    model = ForwardModel()
    predictor = AutowareSIMPL("unused.pt", map_path, "cpu", model)
    closer = ObservedActor(history(2., 0., 0., 3.), "pedestrian")
    predictor.paths(torch.tensor(history(10., 3.5, 0., 5.))[None],
                    [PredictionTarget(np.zeros(3), (closer,))])
    agents, lanes, encoding = model.received
    assert torch.isfinite(encoding).all()
    assert agents[0, 6:11, 0].tolist() == [0., 1., 0., 0., 0.]  # The nearest road user comes first.
    assert agents[1, 6:11, 0].tolist() == [1., 0., 0., 0., 0.]
    np.testing.assert_allclose(agents[1, 0], [0.] + [.5] * 7, atol=1e-6)
    assert (agents[:2, 11] == 1).all() and not agents[2:].any()
    # Two lines of 20 points give four pieces. Lines beyond 150 m are ignored.
    assert (lanes.abs().sum(dim=(1, 2)) > 0).sum() == 4
    np.testing.assert_allclose(encoding[0, 1, :2], [1., 0.], atol=1e-6)
    assert encoding[0, 1, 4] == pytest.approx(2 * np.hypot(8., 3.5) / 100)
    assert not encoding[2:50].any() and not encoding[54:].any()


def test_driving_adapter(map_path):
    adapter = autoware_simpl_driving_adapter(
        lambda seed: ConstantAVStack(), model_path="unused.pt", map_path=map_path, device="cpu",
        model=ForwardModel())
    assert adapter.motion_prediction.paths_id == AUTOWARE_SIMPL_SCORER_ID
    descriptor, paths = adapter.scorer_bindings[AUTOWARE_SIMPL_SCORER_ID]
    assert descriptor.differentiable_inputs == ("states",)
    result = paths(ConstantAVStack(), torch.tensor(history(10., 3.5, 0., 5.))[None],
                   [PredictionTarget(np.zeros(3))])
    assert result.time_step == pytest.approx(.1) and not result.requires_grad


def test_missing_files_name_the_preparation_command(map_path, tmp_path):
    for model, lines in (("missing.pt", map_path), (map_path, "missing.npy")):
        with pytest.raises(FileNotFoundError, match="avsec prep autoware-scoring"):
            AutowareSIMPL(tmp_path / model, tmp_path / lines, "cpu")
