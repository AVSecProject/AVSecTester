"""Optimize a trajectory with the gradient of a motion predictor."""
from __future__ import annotations

from collections.abc import Sequence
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

    def __init__(self, models: Sequence[ControlPerturbation], start: np.ndarray) -> None:
        self.models, self.start = models, start

    def init(self) -> torch.Tensor:
        return torch.from_numpy(self.start.copy()).requires_grad_(True)

    def apply(self, sample: AdversarialSample, delta: torch.Tensor) -> torch.Tensor:
        return _DrivenPositions.apply(delta, self.models[sample.target])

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
    ``history_s`` seconds for ``horizon_s`` seconds. The score is the mean distance in meters over all decisions, or with
    ``closest`` over the decision with the smallest mean distance.
    """

    def __init__(self, route: np.ndarray, time_step: float, decisions: np.ndarray, *,
                 history_s: float, horizon_s: float, interval_s: float,
                 closest: bool = False) -> None:
        self.closest = closest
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
        means = distances.amin(dim=2).unflatten(1, (len(self.decisions), -1)).mean(dim=2)
        return means.amin(dim=1) if self.closest else means.mean(dim=1)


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
    """Score each target scenario and add a penalty for positions beyond the deviation limit.

    Shrinking all offsets after every update would undo progress at the other times.
    """

    def __init__(self, scorers: Sequence[PredictedRouteDistance],
                 models: Sequence[ControlPerturbation]) -> None:
        self.scorers = scorers
        self.limits = [model.limits.max_deviation_m for model in models]
        self.nominals = [torch.from_numpy(model.nominal.positions) for model in models]

    def target_scores(self, images: torch.Tensor, targets: Any) -> torch.Tensor:
        scores = []
        for image, target in zip(images, targets, strict=True):
            excess = ((image - self.nominals[target]).norm(dim=1) - self.limits[target]).clamp(min=0.)
            score = self.scorers[target].target_scores(image[None], [target])[0]
            scores.append(score + _DEVIATION_WEIGHT * excess.mean())
        return torch.stack(scores)


class _Scenarios(DataSource):
    """The perturbations hold the nominal motions, so a sample is only its scenario's index."""

    def __init__(self, count: int) -> None:
        self.count = count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> AdversarialSample:
        if not 0 <= index < self.count:
            raise IndexError(index)
        return AdversarialSample(None, index)


def optimize_by_prediction(
    options: PredictionTrajectoryOptimization, perturbations: Sequence[ControlPerturbation],
    egos: Sequence[np.ndarray],
) -> tuple[np.ndarray, list[float]]:
    """Return the offsets with the lowest mean score over all scenarios, and the visited scores.

    ``egos`` holds the ego positions of each scenario without the attack. Every score describes the
    offsets after each scenario scaled them to its deviation limit. The returned offsets are not
    scaled. The first score belongs to the nominal trajectory and the second to the best random
    start.
    """
    scorers = []
    for perturbation, ego in zip(perturbations, egos, strict=True):
        nominal = perturbation.nominal
        decisions = attacked_decisions(
            nominal.positions, ego, nominal.time_step, min_ahead_m=options.min_ahead_m,
            duration_s=options.duration_s, interval_s=options.interval_s)
        scorers.append(PredictedRouteDistance(
            ego, nominal.time_step, decisions, history_s=options.history_s,
            horizon_s=options.horizon_s, interval_s=options.interval_s,
            closest=options.decisions == "closest"))

    def feasible_scores(deltas: np.ndarray) -> list[float]:
        scores = [scorer.target_scores(
            torch.from_numpy(perturbation.drive(perturbation.project(deltas)).positions),
            [None] * len(deltas)) for scorer, perturbation in zip(scorers, perturbations)]
        return torch.stack(scores).mean(dim=0).tolist()

    zero = perturbations[0].init()
    random = np.random.default_rng(options.start_seed).uniform(
        -1., 1., (options.random_starts, *zero.shape))
    starts = np.concatenate([zero[None], random])
    start = starts[int(np.argmin(feasible_scores(starts)))]
    if len(perturbations) == 1:
        start = perturbations[0].project(start)
    visited = [zero]
    options.optimizer.run(
        _Scenarios(len(perturbations)), _TorchControls(perturbations, start),
        _PenalizedScore(scorers, perturbations), HideObject(),
        monitor=lambda epoch, delta: visited.append(delta.numpy().copy()))
    history = feasible_scores(np.stack(visited))
    return visited[int(np.argmin(history))], history
