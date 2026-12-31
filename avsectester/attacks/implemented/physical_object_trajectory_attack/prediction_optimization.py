"""Optimize a trajectory with the gradient of a motion predictor."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from avsectester.attacks.optimization import (
    AdversarialSample, DataSource, HideObject, Perturbation, Scorer,
)
from avsectester.geometry.polylines import route_progress

from .motion import ControlPerturbation

if TYPE_CHECKING:
    from .offline import PredictionTrajectoryOptimization

# Step of the central differences through the motion model, relative to the largest offset.
_DIFFERENCE_STEP = 1e-3
# Weight of the mean deviation beyond its limit. The deployed trajectory respects the limit.
_DEVIATION_WEIGHT = 20.
_ROUTE_SPACING_M = .5
# Predictions near the end of the clean run can pass the end of the driven route.
_ROUTE_EXTENSION_M = 100.


class _DrivenPositions(torch.autograd.Function):
    """Run the motion model. Central differences supply its derivative."""

    @staticmethod
    def forward(ctx: Any, delta: torch.Tensor, model: ControlPerturbation) -> torch.Tensor:
        ctx.model = model
        ctx.save_for_backward(delta)
        return torch.from_numpy(model.drive(delta.detach().numpy()).positions)

    @staticmethod
    def backward(ctx: Any, *gradients: torch.Tensor) -> tuple[torch.Tensor, None]:
        (delta,) = ctx.saved_tensors
        center, weights = delta.detach().numpy(), gradients[0].numpy()
        steps = _DIFFERENCE_STEP * np.eye(center.size).reshape(center.size, *center.shape)
        driven = ctx.model.drive(center + np.concatenate([steps, -steps])).positions
        changes = (driven[:center.size] - driven[center.size:]) / (2 * _DIFFERENCE_STEP)
        result = (weights * changes).sum(axis=(1, 2)).reshape(center.shape)
        return torch.from_numpy(result), None


class _TorchControls(Perturbation):
    """Expose the control offsets as a tensor for PGD, bounded without the deviation limit."""

    def __init__(self, model: ControlPerturbation, start: np.ndarray) -> None:
        self.model, self.start = model, start

    def init(self) -> torch.Tensor:
        return torch.from_numpy(self.start.copy()).requires_grad_(True)

    def apply(self, sample: AdversarialSample, delta: torch.Tensor) -> torch.Tensor:
        return _DrivenPositions.apply(delta, self.model)

    def project(self, delta: torch.Tensor) -> torch.Tensor:
        return delta.clamp(-1., 1.)


def _extended_route(positions: np.ndarray) -> np.ndarray:
    """Return evenly spaced route points, continued straight past the end."""
    kept = [0]
    for index in range(1, len(positions)):
        if np.linalg.norm(positions[index] - positions[kept[-1]]) >= _ROUTE_SPACING_M:
            kept.append(index)
    if len(kept) < 2:
        raise ValueError("Prediction optimization requires an ego that moves without the attack")
    route = positions[kept]
    step = (route[-1] - route[-2]) / np.linalg.norm(route[-1] - route[-2])
    beyond = np.arange(_ROUTE_SPACING_M, _ROUTE_EXTENSION_M, _ROUTE_SPACING_M)
    return np.concatenate([route, route[-1] + beyond[:, None] * step])


class PredictedRouteDistance(Scorer):
    """Score trajectories by the distance from the car's predicted positions to the ego route.

    At each of ``decisions``, the predictor continues the mean velocity of the last
    ``history_s`` seconds for ``horizon_s`` seconds. The score is the mean distance in meters.
    """

    def __init__(self, route: np.ndarray, time_step: float, decisions: np.ndarray, *,
                 history_s: float, horizon_s: float, interval_s: float) -> None:
        self.route = torch.from_numpy(_extended_route(route))
        self.history = max(1, round(history_s / time_step))
        self.decisions = torch.from_numpy(decisions[decisions >= self.history])
        if not len(self.decisions):
            raise ValueError("The attacked predictions start before the predictor's history")
        self.history_s = self.history * time_step
        count = max(1, round(horizon_s / interval_s))
        self.times = torch.arange(1, count + 1, dtype=torch.float64) * horizon_s / count

    def target_scores(self, images: torch.Tensor, targets: Any) -> torch.Tensor:
        if len(images) != len(targets):
            raise ValueError("Trajectories and targets must have the same batch length")
        current = images[:, self.decisions]
        velocity = (current - images[:, self.decisions - self.history]) / self.history_s
        predicted = current[:, :, None] + velocity[:, :, None] * self.times[None, None, :, None]
        distances = torch.cdist(predicted.flatten(1, 2), self.route.expand(len(images), -1, -1))
        return distances.amin(dim=2).mean(dim=1)


def attacked_decisions(vehicle: np.ndarray, ego: np.ndarray, time_step: float, *,
                       min_ahead_m: float, duration_s: float, interval_s: float) -> np.ndarray:
    """Return the attacked decisions, which end when the vehicle is ``min_ahead_m`` ahead.

    ``vehicle`` and ``ego`` are positions without the attack, one per decision. Distances follow the
    ego route between the two reference points.
    """
    route, vehicle, ego = (np.pad(points, ((0, 0), (0, 1))) for points in (
        _extended_route(ego), vehicle[:len(ego)], ego[:len(vehicle)]))
    ahead = route_progress(vehicle, route) - route_progress(ego, route)
    candidates = np.flatnonzero(ahead >= min_ahead_m)
    if not len(candidates):
        raise ValueError(f"The vehicle is never {min_ahead_m:g} m ahead of the ego")
    last, step = int(candidates[-1]), max(1, round(interval_s / time_step))
    first = max(0, last - round(duration_s / time_step))
    return np.arange(last, first - 1, -step)[::-1].copy()


class _PenalizedScore(Scorer):
    """Add a penalty for positions beyond the deviation limit.

    Shrinking all offsets after every update would undo progress at the other times.
    """

    def __init__(self, scorer: PredictedRouteDistance, model: ControlPerturbation) -> None:
        self.scorer, self.limit = scorer, model.limits.max_deviation_m
        self.nominal = torch.from_numpy(model.nominal.positions)

    def target_scores(self, images: torch.Tensor, targets: Any) -> torch.Tensor:
        excess = ((images - self.nominal).norm(dim=2) - self.limit).clamp(min=0.)
        return self.scorer.target_scores(images, targets) + _DEVIATION_WEIGHT * excess.mean(dim=1)


class _SingleTrajectory(DataSource):
    """The perturbation holds the nominal motion, so the sample carries no data."""

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> AdversarialSample:
        if index != 0:
            raise IndexError(index)
        return AdversarialSample(None, None)


def optimize_by_prediction(
    options: PredictionTrajectoryOptimization, perturbation: ControlPerturbation, ego: np.ndarray,
) -> tuple[np.ndarray, list[float]]:
    """Return the feasible offsets with the lowest score, and the scores that PGD visited.

    The first score belongs to the nominal trajectory and the second to the best random start.
    """
    nominal = perturbation.nominal
    decisions = attacked_decisions(
        nominal.positions, ego, nominal.time_step, min_ahead_m=options.min_ahead_m,
        duration_s=options.duration_s, interval_s=options.interval_s)
    scorer = PredictedRouteDistance(
        ego, nominal.time_step, decisions, history_s=options.history_s,
        horizon_s=options.horizon_s, interval_s=options.interval_s)

    def feasible_scores(deltas: np.ndarray) -> tuple[np.ndarray, list[float]]:
        feasible = perturbation.project(deltas)
        positions = torch.from_numpy(perturbation.drive(feasible).positions)
        return feasible, scorer.target_scores(positions, [None] * len(feasible)).tolist()

    zero = perturbation.init()
    random = np.random.default_rng(options.start_seed).uniform(
        -1., 1., (options.random_starts, *zero.shape))
    starts, scores = feasible_scores(np.concatenate([zero[None], random]))
    visited: list[np.ndarray] = []
    options.optimizer.run(
        _SingleTrajectory(), _TorchControls(perturbation, starts[int(np.argmin(scores))]),
        _PenalizedScore(scorer, perturbation), HideObject(),
        monitor=lambda epoch, delta: visited.append(delta.numpy().copy()))
    candidates, history = feasible_scores(np.stack([zero, *visited]))
    return candidates[int(np.argmin(history))], history
