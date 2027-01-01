"""Epoch-based projected gradient methods over map-style perturbation samples.

They are independent of the threat model: they use ``Perturbation.apply`` and ``Perturbation.project``
with the scorer and objective. Budgets such as Lp balls, [0, 1] boxes and patch masks belong to
``Perturbation``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from avsectester.validation import (
    require_nonnegative_integer, require_positive_integer, require_positive_number,
)

from .interface import (
    OptimizationObjective,
    OptimizationResult,
    DataSource,
    GradientOptimizer,
    Perturbation,
    Scorer,
)


@dataclass
class PGD(GradientOptimizer):
    """Projected sign-gradient descent with one batched scoring pass and update per batch.

    Each epoch shuffles the samples with ``seed`` and keeps the final smaller batch. Images within
    a batch must have equal dimensions. ``tv_weight`` adds that weight times
    ``perturbation.smoothness(delta)`` to the loss, favoring smooth artifacts that survive printing
    and camera sampling. History contains only the mean sample objective per epoch, without it.
    ``verbose`` prints the objective every ``log_every`` epochs.
    A target loss that has no gradient path to the perturbation raises ``ValueError``. A connected
    path with a zero gradient is valid. Smoothness cannot supply a missing target gradient.
    """

    epochs: int = 10
    batch_size: int = 4
    step_size: float = 4.0 / 255.0
    tv_weight: float = 0.0
    seed: int = 0
    verbose: bool = False
    log_every: int = 1

    def __post_init__(self) -> None:
        for name in ("epochs", "batch_size", "log_every"):
            require_positive_integer(getattr(self, name), name)
        require_nonnegative_integer(self.seed, "seed")
        for name in ("step_size", "tv_weight"):
            value = getattr(self, name)
            if not torch.isfinite(torch.tensor(value)) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not isinstance(self.verbose, bool):
            raise TypeError("verbose must be a bool")

    def run(
        self,
        data: DataSource,
        perturbation: Perturbation,
        scorer: Scorer,
        objective: OptimizationObjective,
        *,
        monitor: Callable[[int, torch.Tensor], None] | None = None,
    ) -> OptimizationResult:
        if not scorer.differentiable:
            raise ValueError("PGD needs a differentiable (white-box) scorer. Use NES for black-box")
        if len(data) == 0:
            raise ValueError("PGD requires a nonempty data source")
        rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)
        delta = perturbation.init()
        history: list[float] = []
        if monitor is not None:
            monitor(0, delta.detach())
        for epoch in range(self.epochs):
            order = rng.permutation(len(data))
            total = 0.
            for start in range(0, len(order), self.batch_size):
                samples = [data[int(i)] for i in order[start:start + self.batch_size]]
                losses = _losses(samples, perturbation, delta, scorer, objective)
                target_loss = losses.mean()
                total += float(losses.detach().sum())
                grad = _gradient(target_loss, delta)
                if self.tv_weight:
                    smoothness = perturbation.smoothness(delta)
                    if smoothness.requires_grad:
                        (smooth_grad,) = torch.autograd.grad(smoothness, delta, allow_unused=True)
                        if smooth_grad is not None:
                            grad = grad + self.tv_weight * smooth_grad
                with torch.no_grad():
                    delta = perturbation.project(delta - self.step_size * grad.sign())
                delta.requires_grad_(True)
            history.append(total / len(data))
            if monitor is not None:
                monitor(epoch + 1, delta.detach())
            if self.verbose and ((epoch + 1) % self.log_every == 0 or epoch + 1 == self.epochs):
                print(f"  epoch {epoch + 1:4d}  objective {history[-1]:.4f}")

        return OptimizationResult(delta=delta.detach(), export=perturbation.export(delta),
                                  history=history,
                                  final_score=_mean_score(data, perturbation, delta, scorer, self.batch_size))


@dataclass
class Adam(GradientOptimizer):
    """Projected Adam with a one-cycle step size, for one perturbation shared by many samples.

    Each update averages the gradients of ``accumulation`` batches of ``batch_size`` samples, so the
    memory use depends on ``batch_size`` only. The step size rises to ``step_size`` during the first
    tenth of the updates and then falls. An epoch shuffles the samples with ``seed`` and ends with
    a smaller update if the samples do not fill the last one. Images within a batch must have equal
    dimensions. History contains the mean sample objective per epoch.
    """

    epochs: int = 100
    batch_size: int = 4
    accumulation: int = 1
    step_size: float = .03
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("epochs", "batch_size", "accumulation"):
            require_positive_integer(getattr(self, name), name)
        require_nonnegative_integer(self.seed, "seed")
        require_positive_number(self.step_size, "step_size")

    def run(
        self,
        data: DataSource,
        perturbation: Perturbation,
        scorer: Scorer,
        objective: OptimizationObjective,
        *,
        monitor: Callable[[int, torch.Tensor], None] | None = None,
    ) -> OptimizationResult:
        if not scorer.differentiable:
            raise ValueError("Adam needs a differentiable (white-box) scorer")
        if len(data) == 0:
            raise ValueError("Adam requires a nonempty data source")
        rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)
        delta = perturbation.init().detach().requires_grad_(True)
        update = self.batch_size * self.accumulation
        optimizer = torch.optim.Adam([delta], lr=self.step_size, betas=(.9, .99))
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, self.step_size, total_steps=self.epochs * -(-len(data) // update) + 1,
            pct_start=.1, final_div_factor=10.)
        history: list[float] = []
        if monitor is not None:
            monitor(0, delta.detach())
        for epoch in range(self.epochs):
            order, total = rng.permutation(len(data)), 0.
            for first in range(0, len(data), update):
                chosen = order[first:first + update]
                gradient = torch.zeros_like(delta)
                for start in range(0, len(chosen), self.batch_size):
                    samples = [data[int(index)] for index in chosen[start:start + self.batch_size]]
                    losses = _losses(samples, perturbation, delta, scorer, objective)
                    total += float(losses.detach().sum())
                    gradient += _gradient(losses.sum() / len(chosen), delta)
                delta.grad = gradient
                optimizer.step()
                schedule.step()
                with torch.no_grad():
                    delta.copy_(perturbation.project(delta))
            history.append(total / len(data))
            if monitor is not None:
                monitor(epoch + 1, delta.detach())
        result = delta.detach()
        return OptimizationResult(delta=result, export=perturbation.export(result), history=history,
                                  final_score=_mean_score(data, perturbation, result, scorer, self.batch_size))


def _images(samples, perturbation, delta):
    images = [perturbation.apply(sample, delta) for sample in samples]
    if any(image.shape != images[0].shape for image in images):
        raise ValueError("Images in the same batch must have equal dimensions")
    return torch.stack(images)


def _losses(samples, perturbation, delta, scorer, objective) -> torch.Tensor:
    losses = objective.loss(scorer.target_scores(
        _images(samples, perturbation, delta), [sample.target for sample in samples]))
    if not torch.is_tensor(losses) or losses.shape != (len(samples),):
        raise ValueError("The objective must return one loss per image, shape (B,)")
    return losses


def _mean_score(data, perturbation, delta, scorer, batch_size) -> float:
    total = 0.
    with torch.no_grad():
        for start in range(0, len(data), batch_size):
            samples = [data[i] for i in range(start, min(start + batch_size, len(data)))]
            scores = scorer.target_scores(_images(samples, perturbation, delta),
                                          [sample.target for sample in samples])
            if not torch.is_tensor(scores) or scores.shape != (len(samples),):
                raise ValueError("The scorer must return one score per image, shape (B,)")
            total += float(scores.sum())
    return total / len(data)


def _gradient(loss: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Return the target gradient and reject a disconnected target loss."""
    if not loss.requires_grad:
        raise ValueError("The target loss has no gradient to the perturbation")
    (grad,) = torch.autograd.grad(loss, delta, allow_unused=True)
    if grad is None:
        raise ValueError("The target loss has no gradient to the perturbation")
    return grad


__all__ = [
    'PGD',
    'Adam',
]
