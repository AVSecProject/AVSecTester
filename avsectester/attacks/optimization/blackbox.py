"""Gradient-free algorithms with batched candidate queries and deterministic sampling.

Each query calls the perturbation and scorer. The algorithms have no rendering assumptions.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from avsectester.validation import require_nonnegative_integer, require_positive_integer

from .interface import (
    OptimizationObjective,
    OptimizationResult,
    DataSource,
    GradientOptimizer,
    Perturbation,
    Scorer,
)


def _query(candidates, sample, perturbation: Perturbation, scorer: Scorer,
           objective: OptimizationObjective, batch_size: int, name: str):
    """Return the scores and losses of the candidates on one sample, querying in batches."""
    images = [perturbation.apply(sample, candidate) for candidate in candidates]
    scores, losses = [], []
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size]
        values = np.asarray(scorer.target_scores(batch, [sample.target] * len(batch)))
        if values.shape != (len(batch),):
            raise ValueError(f"{name} scorer must return one score per input, shape (B,)")
        batch_losses = np.asarray(objective.loss(values))
        if batch_losses.shape != values.shape:
            raise ValueError(f"{name} objective must return one loss per input, shape (B,)")
        scores.extend(values.tolist())
        losses.extend(batch_losses.tolist())
    return scores, losses


@dataclass
class NES(GradientOptimizer):
    """Estimate gradients over one seeded sample, querying candidates in batches per step.

    Each step uses ``population_size // 2`` antithetic Gaussian sampling pairs.
    """

    steps: int = 40
    population_size: int = 20
    sigma: float = 0.08
    learning_rate: float = 0.03
    seed: int = 0
    verbose: bool = False
    log_every: int = 5
    batch_size: int = 4

    def __post_init__(self) -> None:
        for name in ("steps", "population_size", "log_every", "batch_size"):
            require_positive_integer(getattr(self, name), name)
        if self.population_size < 2 or self.population_size % 2:
            raise ValueError("population_size must be an even integer of at least two")
        require_nonnegative_integer(self.seed, "seed")
        for name in ("sigma", "learning_rate"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not isinstance(self.verbose, bool):
            raise TypeError("verbose must be a bool")

    def run(
        self,
        data: DataSource,
        perturbation: Perturbation,
        scorer: Scorer,
        objective: OptimizationObjective,
        *,
        monitor: Callable[[int, np.ndarray], None] | None = None,
    ) -> OptimizationResult:
        if len(data) == 0:
            raise ValueError("NES requires a nonempty data source")
        rng = np.random.default_rng(self.seed)
        sample = data[int(rng.integers(len(data)))]

        def evaluate(candidates):
            return _query(candidates, sample, perturbation, scorer, objective, self.batch_size, "NES")

        delta = perturbation.init()
        (final_score,), (loss,) = evaluate([delta])
        history = [float(loss)]
        if monitor is not None:
            monitor(0, delta.copy())
        pairs = self.population_size // 2
        for step in range(self.steps):
            noises = []
            candidates = []
            for _ in range(pairs):
                eps = rng.standard_normal(delta.shape).astype(delta.dtype)
                noises.append(eps)
                candidates.extend([perturbation.project(delta + self.sigma * eps),
                                   perturbation.project(delta - self.sigma * eps)])
            _, losses = evaluate(candidates)
            grad = np.zeros_like(delta)
            for index, eps in enumerate(noises):
                grad += (losses[2 * index] - losses[2 * index + 1]) * eps
            grad /= 2 * self.sigma * pairs
            delta = perturbation.project(delta - self.learning_rate * grad)
            (final_score,), (loss,) = evaluate([delta])
            history.append(float(loss))
            if monitor is not None:
                monitor(step + 1, delta.copy())
            if self.verbose and (step % self.log_every == 0 or step == self.steps - 1):
                print(f"  step {step:3d}  score {history[-1]:.4f}")
        return OptimizationResult(
            delta=delta,
            export=perturbation.export(delta),
            history=history,
            final_score=float(final_score),
        )


@dataclass
class ParticleSwarm(GradientOptimizer):
    """Particle swarm optimization over the mean loss of all samples.

    The first particle starts at ``perturbation.init()`` and the others uniformly within
    ``radius`` of it. A particle moves by ``inertia`` times its last step, plus random pulls toward
    its own best position, scaled by ``cognitive``, and toward the best one of the swarm, scaled by
    ``social``. Defaults follow Zhang et al., "On Adversarial Robustness of Trajectory Prediction
    for Autonomous Vehicles" (CVPR 2022). The result is the best queried position. History holds
    its loss after each iteration.
    """

    steps: int = 100
    particles: int = 10
    inertia: float = 1.
    cognitive: float = .5
    social: float = .3
    radius: float = 1.
    seed: int = 0
    batch_size: int = 10

    def __post_init__(self) -> None:
        for name in ("steps", "particles", "batch_size"):
            require_positive_integer(getattr(self, name), name)
        require_nonnegative_integer(self.seed, "seed")
        for name in ("inertia", "cognitive", "social", "radius"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")

    def run(
        self,
        data: DataSource,
        perturbation: Perturbation,
        scorer: Scorer,
        objective: OptimizationObjective,
        *,
        monitor: Callable[[int, np.ndarray], None] | None = None,
    ) -> OptimizationResult:
        if len(data) == 0:
            raise ValueError("ParticleSwarm requires a nonempty data source")
        samples = [data[index] for index in range(len(data))]
        rng = np.random.default_rng(self.seed)

        def evaluate(candidates) -> tuple[np.ndarray, np.ndarray]:
            results = [_query(candidates, sample, perturbation, scorer, objective, self.batch_size,
                              "ParticleSwarm") for sample in samples]
            scores, losses = (np.mean(values, axis=0) for values in zip(*results))
            return scores, losses

        start = np.asarray(perturbation.init())
        offsets = rng.uniform(-self.radius, self.radius, (self.particles, *start.shape))
        offsets[0] = 0.
        positions = np.stack([perturbation.project(start + offset) for offset in offsets])
        velocities = np.zeros_like(positions)
        scores, losses = evaluate(positions)
        best_positions, best_losses, best_scores = positions.copy(), losses, scores
        leader = int(best_losses.argmin())
        history = [float(best_losses[leader])]
        if monitor is not None:
            monitor(0, best_positions[leader].copy())
        for step in range(self.steps):
            own, shared = rng.uniform(size=(2, *positions.shape))
            velocities = (self.inertia * velocities
                          + self.cognitive * own * (best_positions - positions)
                          + self.social * shared * (best_positions[leader] - positions))
            moved = np.stack([perturbation.project(value) for value in positions + velocities])
            # A particle that the projection stops must not keep its speed.
            velocities, positions = moved - positions, moved
            scores, losses = evaluate(positions)
            better = losses < best_losses
            best_positions[better] = positions[better]
            best_losses = np.where(better, losses, best_losses)
            best_scores = np.where(better, scores, best_scores)
            leader = int(best_losses.argmin())
            history.append(float(best_losses[leader]))
            if monitor is not None:
                monitor(step + 1, best_positions[leader].copy())
        delta = best_positions[leader]
        return OptimizationResult(delta=delta, export=perturbation.export(delta), history=history,
                                  final_score=float(best_scores[leader]))


__all__ = [
    'NES',
    'ParticleSwarm',
]
