"""Run Autoware's neural motion predictor for attacks on the vehicles that it predicts.

Hosted Autoware runs its SIMPL model behind ROS topics and gives no gradients. This module runs the
same weights in the experiment process, from the TorchScript file and the map polylines that
``avsec prep autoware-scoring`` writes. Preprocessing follows ``autoware_simpl_prediction`` in
Autoware 1.9.0. Autoware additionally keeps only paths with a confidence of at least 0.15.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
import torch

from avsectester.closed_loop.avstacks.base import AVStack
from avsectester.closed_loop.avstacks.driving_adapter import DrivingAdapter, ScorerDescriptor
from avsectester.closed_loop.avstacks.motion_prediction import (
    MotionPrediction, PredictedPaths, PredictionTarget,
)

AUTOWARE_SIMPL_SCORER_ID = "autoware_simpl.predicted_paths"
'Scorer bound to the paths that Autoware\'s neural predictor expects for a vehicle.'

# autoware_simpl_prediction/config/simpl.param.yaml.
_AGENTS, _PAST = 50, 8
_POLYLINES, _POINTS = 300, 10
_RANGE_M, _BREAK_M = 150., 5.
# Order of the one-hot labels: car, pedestrian, motorcyclist, cyclist, large vehicle.
_LABELS = {"vehicle": 0, "car": 0, "pedestrian": 1, "motorcycle": 2, "bicycle": 3, "cyclist": 3,
           "truck": 4, "bus": 4}
_ATTRIBUTES = 12
_ENCODING_RADIUS_M = 100.
# Interval between two outputs of Autoware's object tracker, and between two predicted positions.
_TIME_STEP_S = .1


def _rotate(vectors: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Express world vectors in a frame with heading ``yaw``."""
    cosine, sine = torch.cos(yaw), torch.sin(yaw)
    return torch.stack((vectors[..., 0] * cosine + vectors[..., 1] * sine,
                        vectors[..., 1] * cosine - vectors[..., 0] * sine), dim=-1)


def _line_centers(lines: np.ndarray) -> np.ndarray:
    """Return the point halfway along each polyline."""
    centers = []
    for line in lines:
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        centers.append([np.interp(arc[-1] / 2, arc, line[:, axis]) for axis in (0, 1)])
    return np.array(centers)


# Predictions per model call. Each needs about 0.4 GB of GPU memory, and 2 GB with gradients.
_BATCH = 8


class AutowareSIMPL:
    """Autoware's SIMPL predictor as a differentiable function of one vehicle's motion.

    ``model`` replaces the module at ``model_path``. It maps the agent, map and relative position
    tensors of one scene to mode confidences ``(50, 6)`` and states ``(50, 6, 80, 4)``.
    """

    def __init__(self, model_path: str | Path, map_path: str | Path, device: str = "cuda:0",
                 model: Any = None) -> None:
        for path, needed in ((Path(model_path), model is None), (Path(map_path), True)):
            if needed and not path.is_file():
                raise FileNotFoundError(f"Missing {path}. Run avsec prep autoware-scoring")
        if model is None:
            model = torch.jit.freeze(torch.jit.load(str(model_path), map_location=device).eval())
        self.device = torch.device(device)
        self.model = model.eval()
        for parameter in self.model.parameters():  # ScriptModule has no requires_grad_.
            parameter.requires_grad_(False)
        self.lines = np.load(map_path)
        self._centers = _line_centers(self.lines)
        # An attack repeats the same scenes for many candidates.
        self._scene_nodes = lru_cache(maxsize=256)(self._map_nodes)

    def _map_nodes(self, *pose: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the map tensor and the center and direction of each polyline in the ego frame."""
        ego = np.array(pose)
        near = self.lines[np.linalg.norm(self._centers - ego[:2], axis=1) <= _RANGE_M]
        points = near.reshape(-1, 2)
        pieces, start = [], 0
        for index in range(1, len(points) + 1):
            if (index == len(points) or index - start >= _POINTS
                    or np.linalg.norm(points[index] - points[index - 1]) > _BREAK_M):
                pieces.append(points[start:index])
                start = index
        if not pieces:
            raise ValueError("The predictor map has no polylines near the ego vehicle")
        centers = np.concatenate([_line_centers([piece]) for piece in pieces])
        order = np.argsort(np.linalg.norm(centers - ego[:2], axis=1), kind="stable")[:_POLYLINES]
        tensor = np.zeros((_POLYLINES, _POINTS, 4))
        nodes = np.zeros((_POLYLINES, 2))
        directions = np.zeros((_POLYLINES, 2))
        cosine, sine = np.cos(ego[2]), np.sin(ego[2])
        to_ego = np.array([[cosine, -sine], [sine, cosine]])
        for row, index in enumerate(order):
            piece = (pieces[index] - ego[:2]) @ to_ego
            nodes[row] = (centers[index] - ego[:2]) @ to_ego
            ends = piece[-1] - piece[0]
            directions[row] = ends / np.clip(np.linalg.norm(ends), 1e-6, 1e9)
            heading = np.arctan2(directions[row, 1], directions[row, 0])
            cosine_h, sine_h = np.cos(heading), np.sin(heading)
            local = (piece - nodes[row]) @ np.array([[cosine_h, -sine_h], [sine_h, cosine_h]])
            count = len(local) - 1
            tensor[row, :count, :2] = (local[1:] + local[:-1]) / 2
            tensor[row, :count, 2:] = local[1:] - local[:-1]
        valid = np.arange(_POLYLINES) < len(order)
        return (torch.as_tensor(tensor, device=self.device),
                torch.as_tensor(np.concatenate([nodes, directions], axis=1), device=self.device),
                torch.as_tensor(valid, device=self.device))

    @staticmethod
    def _agent_rows(states: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Return the ``(N, 12, 8)`` agent tensor in the frame of each agent's last state."""
        current = states[:, -1:]
        yaw = current[..., 2]
        positions = _rotate(states[..., :2] - current[..., :2], yaw)
        moves = torch.cat((torch.zeros_like(positions[:, :1]), positions[:, 1:] - positions[:, :-1]),
                          dim=1)
        headings = states[..., 2] - yaw
        one_hot = torch.nn.functional.one_hot(labels, 5).to(states)[:, None].expand(-1, _PAST, -1)
        rows = torch.cat((moves, torch.cos(headings)[..., None], torch.sin(headings)[..., None],
                          _rotate(states[..., 3:], yaw), one_hot, torch.ones_like(yaw).expand(
                              -1, _PAST)[..., None]), dim=2)
        return rows.transpose(1, 2)

    @staticmethod
    def _relative_positions(nodes: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Encode the direction and distance between all pairs of each scene's ``(B, N, 4)`` nodes."""
        centers, vectors = nodes[..., :2], nodes[..., 2:]
        offsets = centers[:, None] - centers[:, :, None]
        # The square root has no derivative at zero, where the distance is constant.
        squared = offsets.square().sum(dim=-1)
        distances = torch.where(squared > 0, squared.clamp(min=1e-18).sqrt(), 0.)
        lengths = vectors.norm(dim=-1)
        columns, rows = vectors[:, None], vectors[:, :, None]

        def angles(first, second, scale):
            cosine = (first * second).sum(dim=-1)
            sine = first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]
            return cosine / scale.clamp(1e-6, 1e9), sine / scale.clamp(1e-6, 1e9)

        turn = angles(columns, rows, lengths[:, None] * lengths[:, :, None])
        bearing = angles(columns, offsets, lengths[:, None] * distances)
        encoding = torch.stack((*turn, *bearing, 2 * distances / _ENCODING_RADIUS_M), dim=-1)
        return encoding * (valid[:, :, None] & valid[:, None, :])[..., None]

    def _road_users(self, states: torch.Tensor, target: PredictionTarget) -> tuple[Any, ...]:
        """Return agent tensor, nodes, node validity and the attacked vehicle's row, on the CPU."""
        if states.shape != (_PAST, 5):
            raise ValueError(f"The predictor needs {_PAST} observed states of the attacked vehicle")
        others = [other for other in target.others if other.category in _LABELS]
        histories = torch.stack([states, *(
            torch.as_tensor(np.asarray(other.states, dtype=float)) for other in others)])
        labels = torch.tensor([_LABELS[target.category], *(_LABELS[other.category] for other in others)])
        origin = torch.as_tensor(np.asarray(target.ego, dtype=float))
        distances = (histories[:, -1, :2] - origin[:2]).norm(dim=1).detach()
        order = torch.argsort(distances, stable=True)[:_AGENTS]
        rank = (order == 0).nonzero()
        if not len(rank):
            raise ValueError("The attacked vehicle is not among the 50 nearest road users")
        count = len(order)
        rows = self._agent_rows(histories[order], labels[order])
        agents = torch.cat((rows, rows.new_zeros(_AGENTS - count, _ATTRIBUTES, _PAST)))
        current = histories[order, -1]
        headings = current[:, 2] - origin[2]
        nodes = torch.cat((_rotate(current[:, :2] - origin[:2], origin[2]),
                           torch.cos(headings)[:, None], torch.sin(headings)[:, None]), dim=1)
        nodes = torch.cat((nodes, nodes.new_zeros(_AGENTS - count, 4)))
        return agents, nodes, torch.arange(_AGENTS) < count, int(rank[0, 0])

    def _run(self, agents: torch.Tensor, lanes: torch.Tensor,
             encoding: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the model on a batch, although it only accepts single scenes."""
        inputs = agents.float(), lanes.float(), encoding.float()
        # vmap cannot run graphs that the TorchScript executor has fused, and a fused graph from a
        # single scene would be reused for the next batch. No call may therefore fuse.
        with torch.jit.optimized_execution(False):
            if len(agents) == 1:
                confidences, futures = self.model(*(value[0] for value in inputs))
                return confidences[None], futures[None]
            return torch.func.vmap(lambda *scene: self.model(*scene))(*inputs)

    def paths(self, states: torch.Tensor, targets: Sequence[PredictionTarget]) -> PredictedPaths:
        """Predict each ``(8, 5)`` vehicle history in its own scene."""
        if len(states) != len(targets):
            raise ValueError("states requires one target per vehicle history")
        attacked = states.to("cpu", torch.float64)
        results = []
        for first in range(0, len(targets), _BATCH):
            chosen = slice(first, first + _BATCH)
            agents, nodes, valid, rows = zip(*(
                self._road_users(state, target)
                for state, target in zip(attacked[chosen], targets[chosen])))
            lanes, lane_nodes, lane_valid = zip(*(
                self._scene_nodes(*np.asarray(target.ego, dtype=float).tolist())
                for target in targets[chosen]))
            encoding = self._relative_positions(
                torch.cat((torch.stack(nodes).to(self.device), torch.stack(lane_nodes)), dim=1),
                torch.cat((torch.stack(valid).to(self.device), torch.stack(lane_valid)), dim=1))
            confidences, futures = self._run(
                torch.stack(agents).to(self.device), torch.stack(lanes), encoding)
            index = torch.arange(len(rows), device=self.device), torch.tensor(rows, device=self.device)
            current = attacked[chosen, -1].to(self.device)[:, None, None]
            local = futures[index][..., :2].double()
            cosine, sine = torch.cos(current[..., 2]), torch.sin(current[..., 2])
            world = torch.stack((local[..., 0] * cosine - local[..., 1] * sine,
                                 local[..., 0] * sine + local[..., 1] * cosine), dim=-1)
            results.append((world + current[..., :2], confidences[index].double()))
        positions, scores = (torch.cat(values) for values in zip(*results))
        return PredictedPaths(positions, scores, _TIME_STEP_S)


__all__ = ['AUTOWARE_SIMPL_SCORER_ID', 'AutowareSIMPL', 'autoware_simpl_driving_adapter']


def autoware_simpl_driving_adapter(
    factory: Callable[[int], AVStack], *, model_path: str | Path, map_path: str | Path,
    device: str = "cuda:0", model: Any = None,
) -> DrivingAdapter:
    """Bind Autoware's neural predictor to a driving system that Autoware controls externally.

    The predictor loads on the first score and is released with the scored driving system.
    Hosted Autoware must run the same predictor: ``prediction_model: simpl``.
    """
    predictors: WeakKeyDictionary[AVStack, AutowareSIMPL] = WeakKeyDictionary()

    def paths(avstack: AVStack, states: torch.Tensor,
              targets: Sequence[PredictionTarget]) -> PredictedPaths:
        if avstack not in predictors:
            predictors[avstack] = AutowareSIMPL(model_path, map_path, device, model)
        return predictors[avstack].paths(states, targets)

    descriptor = ScorerDescriptor(
        AUTOWARE_SIMPL_SCORER_ID, {"states": "B x 8 x 5 observed states of the attacked vehicle"},
        {"paths": "PredictedPaths in world coordinates"}, {"paths": "PredictedPaths"}, ("states",),
    )
    return DrivingAdapter(factory, scorers=[(descriptor, paths)], motion_prediction=MotionPrediction(
        AUTOWARE_SIMPL_SCORER_ID, _PAST, _TIME_STEP_S))
