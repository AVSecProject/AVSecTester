"""Optimize a trajectory against the motion predictor of the driving system."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from avsectester.attacks.optimization import (
    AdversarialSample, DataSource, HideObject, Perturbation, Scorer,
)
from avsectester.closed_loop.avstacks.driving_adapter import DrivingAdapter
from avsectester.closed_loop.avstacks.motion_prediction import (
    MotionPrediction, ObservedActor, PredictedPaths, PredictionTarget,
)
from avsectester.data_types import ActorState, WorldSnapshot
from avsectester.execution.services import ClosedLoopSession
from avsectester.geometry.polylines import route_progress

from .motion import ControlPerturbation, DrivenMotion, NominalMotion

if TYPE_CHECKING:
    from .offline import PredictionTrajectoryOptimization

# Step of the central differences through the motion model, relative to the largest offset.
_DIFFERENCE_STEP = 1e-3
# Weight of the mean deviation beyond its limit. The deployed trajectory respects the limit.
_DEVIATION_WEIGHT = 20.
_ROUTE_SPACING_M = .5
# Predictions near the end of the clean run can pass the end of the driven route.
_ROUTE_EXTENSION_M = 100.
# Width of the smooth step with which a vehicle enters the ego's path.
_OVERLAP_WIDTH_M = .2


def motion_prediction(adapter: DrivingAdapter | None) -> MotionPrediction:
    """Return the driving system's predictor access or explain what is missing."""
    prediction = None if adapter is None else adapter.motion_prediction
    if prediction is None:
        raise ValueError("This optimization requires a driving system whose adapter binds "
                         "motion_prediction")
    return prediction


def _observed(motion: DrivenMotion | NominalMotion, box_center: Sequence[float]) -> np.ndarray:
    """Return ``(..., decisions, 5)`` states of the box center, as a predictor observes them."""
    cosine, sine = np.cos(motion.yaws), np.sin(motion.yaws)
    x, y = box_center[:2]
    center = motion.positions + np.stack([x * cosine - y * sine, x * sine + y * cosine], axis=-1)
    return np.concatenate([center, np.stack(
        [motion.yaws, motion.speeds * cosine, motion.speeds * sine], axis=-1)], axis=-1)


class _DrivenStates(torch.autograd.Function):
    """Run the motion model. Central differences supply its derivative."""

    @staticmethod
    def forward(ctx: Any, delta: torch.Tensor, scene: _Scene) -> torch.Tensor:
        ctx.scene = scene
        ctx.save_for_backward(delta)
        return torch.from_numpy(scene.drive(delta.detach().numpy()))

    @staticmethod
    def backward(ctx: Any, *gradients: torch.Tensor) -> tuple[torch.Tensor, None]:
        (delta,) = ctx.saved_tensors
        center, weights = delta.detach().numpy(), gradients[0].numpy()
        steps = _DIFFERENCE_STEP * np.eye(center.size).reshape(center.size, *center.shape)
        driven = ctx.scene.drive(center + np.concatenate([steps, -steps]))
        changes = (driven[:center.size] - driven[center.size:]) / (2 * _DIFFERENCE_STEP)
        result = (weights * changes).sum(axis=(1, 2)).reshape(center.shape)
        return torch.from_numpy(result), None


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


@dataclass(frozen=True)
class AttackedScene:
    """One prepared segment: the vehicle's motion model and its closed loop without the attack."""

    perturbation: ControlPerturbation
    snapshots: tuple[WorldSnapshot, ...]
    ego_positions: np.ndarray
    vehicle_id: str


def _actor_state(state: ActorState) -> list[float]:
    center = state.box_transform()
    velocity = state.velocity or (0., 0., 0.)
    return [float(center[0, 3]), float(center[1, 3]), math.atan2(center[1, 0], center[0, 0]),
            *velocity[:2]]


class _Scene:
    """What the predictor observes at the attacked decisions of one segment."""

    def __init__(self, scene: AttackedScene, options: PredictionTrajectoryOptimization,
                 prediction: MotionPrediction) -> None:
        self.model = scene.perturbation
        nominal = self.model.nominal
        self.stride = max(1, round(prediction.time_step / nominal.time_step))
        if not math.isclose(self.stride * nominal.time_step, prediction.time_step, rel_tol=1e-3):
            raise ValueError(f"The predictor needs samples every {prediction.time_step:g} s, which is "
                             f"not a multiple of the decision interval {nominal.time_step:g} s")
        decisions = attacked_decisions(
            nominal.positions, scene.ego_positions, nominal.time_step,
            min_ahead_m=options.min_ahead_m, duration_s=options.duration_s,
            interval_s=options.interval_s)
        past = self.stride * np.arange(1 - prediction.history_steps, 1)
        # The last prediction needs at least one later position to be compared with.
        usable = (decisions + past[0] >= 0) & (decisions + self.stride < len(nominal))
        if not usable.any():
            raise ValueError("The attacked predictions start before the predictor's history")
        self.windows = decisions[usable][:, None] + past
        self.box_center = nominal.states[0].box_center
        category = nominal.states[0].category or "vehicle"
        self.targets = tuple(self._target(scene, window, category) for window in self.windows)
        steps = max(1, round(options.horizon_s / prediction.time_step))
        self.future = self.stride * np.arange(1, steps + 1)
        self.limit = self.model.limits.max_deviation_m
        self.heading_limit = math.radians(self.model.limits.max_heading_deviation_deg)
        self.nominal = torch.from_numpy(_observed(nominal, self.box_center)[:, :3])
        self.route = torch.from_numpy(_extended_route(scene.ego_positions))
        self.braking = options.braking if options.goal == "ego_braking" else None
        if self.braking is not None:
            self._set_ego(scene)

    def _set_ego(self, scene: AttackedScene) -> None:
        """Keep the ego's position along its route and its speed at the attacked decisions."""
        seen = [scene.snapshots[window[-1]] for window in self.windows]
        vehicle, ego = self.model.nominal.states[0].extent, seen[0].ego.extent
        if vehicle is None or ego is None:
            raise ValueError("ego_braking requires the box extents of the vehicle and the ego")
        self.half_lengths, self.half_widths = ((vehicle[axis] + ego[axis]) / 2 for axis in (0, 1))
        centers = torch.tensor([_actor_state(snapshot.ego)[:2] for snapshot in seen],
                               dtype=torch.float64)
        self.ego_progress = self.along_route(centers)[0]
        self.ego_speeds = torch.tensor([snapshot.ego_speed for snapshot in seen], dtype=torch.float64)

    def along_route(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the progress along the ego route and the lateral distance of ``(..., 2)`` points."""
        steps = self.route[1:] - self.route[:-1]
        lengths = steps.norm(dim=1)
        progress = torch.cat((lengths.new_zeros(1), lengths.cumsum(dim=0)))
        middles = ((self.route[1:] + self.route[:-1]) / 2).numpy()
        # NumPy, because PyTorch spends far longer on starting its threads than on this search.
        distances = points.detach().reshape(-1, 1, 2).numpy() - middles
        nearest = torch.from_numpy(np.square(distances).sum(axis=2).argmin(axis=1)).reshape(
            points.shape[:-1])
        ahead = (steps / lengths[:, None])[nearest]
        offsets = points - self.route[nearest]
        lateral = offsets[..., 1] * ahead[..., 0] - offsets[..., 0] * ahead[..., 1]
        return progress[nearest] + (offsets * ahead).sum(dim=-1), lateral.abs()

    def missing_deceleration(self, paths: torch.Tensor, speeds: torch.Tensor,
                             part: slice = slice(None)) -> torch.Tensor:
        """Return by how much each ``(steps, 2)`` path misses the largest deceleration of the ego.

        ``speeds`` are the vehicle's speeds at the decisions, and ``part`` selects these decisions
        among the attacked ones. The step that requires the hardest braking counts. A vehicle
        beside or behind the ego requires none.
        """
        rule = self.braking
        assert rule is not None
        progress, lateral = self.along_route(paths)
        gap = progress - self.ego_progress[part, None] - self.half_lengths
        room = gap + speeds[:, None] ** 2 / (2 * rule.vehicle_deceleration_mps2) - rule.stop_margin_m
        # The smallest distance that still allows a stop with the largest deceleration.
        shortest = self.ego_speeds[part, None] ** 2 / (2 * rule.max_deceleration_mps2)
        required = rule.max_deceleration_mps2 * shortest / torch.maximum(room, shortest).clamp(min=1e-6)
        inside = torch.sigmoid(
            (self.half_widths + rule.lateral_margin_m - lateral) / _OVERLAP_WIDTH_M)
        return rule.max_deceleration_mps2 - (required * inside * gap.clamp(0., 1.)).amax(dim=1)

    @staticmethod
    def _target(scene: AttackedScene, window: np.ndarray, category: str) -> PredictionTarget:
        seen = [scene.snapshots[index] for index in window]
        others = []
        for identity, actor in seen[-1].actors.items():
            states = [snapshot.actors.get(identity) for snapshot in seen]
            if identity != scene.vehicle_id and all(state is not None for state in states):
                others.append(ObservedActor(np.array([_actor_state(state) for state in states]),
                                            actor.category or "vehicle"))
        return PredictionTarget(np.array(_actor_state(seen[-1].ego)[:3]), tuple(others), category)

    def drive(self, delta: np.ndarray) -> np.ndarray:
        """Return the observed states for control offsets of shape ``(..., 2, knots)``."""
        return _observed(self.model.drive(delta), self.box_center)

    def excess(self, states: torch.Tensor) -> torch.Tensor:
        """Return the mean excess over the deviation limits in meters.

        The heading counts in meters by its share of its limit.
        """
        change = states[:, :3] - self.nominal
        heading = change[:, 2].abs() / self.heading_limit * self.limit
        return sum((value - self.limit).clamp(min=0.).mean()
                   for value in (change[:, :2].norm(dim=1), heading))


def _goal_losses(goal: str, paths: PredictedPaths, scene: _Scene, states: torch.Tensor,
                 decisions: np.ndarray, part: slice = slice(None)) -> torch.Tensor:
    """Return one loss per prediction, in m/s^2 for ``ego_braking`` and otherwise in meters.

    ``ego_braking`` uses the most confident mode. The other goals average the modes by confidence.
    """
    predicted = torch.as_tensor(paths.positions).cpu()
    confidences = torch.as_tensor(paths.confidences).cpu()
    steps = min(len(scene.future), predicted.shape[2])
    indices = decisions[:, None] + scene.future[:steps]
    exists = torch.from_numpy(indices < len(states))
    driven = states[torch.from_numpy(np.minimum(indices, len(states) - 1))]
    predicted = predicted[:, :, :steps]
    if goal == "ego_braking":
        likely = predicted[torch.arange(len(predicted)), confidences.argmax(dim=1)]
        return scene.missing_deceleration(
            likely, states[torch.from_numpy(decisions), 3:].norm(dim=1), part)
    if goal == "ego_route":
        points = predicted.flatten(1, 2)
        values = torch.cdist(points, scene.route.expand(len(points), -1, -1)).amin(dim=2)
        values, exists = values.unflatten(1, predicted.shape[1:3]), torch.ones_like(exists)
    else:
        error = predicted - driven[:, None, :, :2]
        if goal in ("average_error", "final_error"):
            values = -error.norm(dim=3)
            if goal == "final_error":
                last = exists.sum(dim=1) - 1
                exists = torch.arange(steps).expand_as(exists) == last[:, None]
        else:
            ahead = torch.stack((torch.cos(driven[..., 2]), torch.sin(driven[..., 2])), dim=2)[:, None]
            left = torch.stack((-ahead[..., 1], ahead[..., 0]), dim=3)
            direction = {"left": left, "right": -left, "front": ahead, "rear": -ahead}[goal]
            values = -(error * direction).sum(dim=3)
    weights = exists[:, None].to(values)
    means = (values * weights).sum(dim=2) / weights.sum(dim=2)
    return (means * confidences).sum(dim=1) / confidences.sum(dim=1)


class PredictionScorer(Scorer):
    """Score control offsets by what the driving system then predicts for the vehicle.

    Inputs are offsets of shape ``(2, knots)`` and targets are scene indices. Tensors that require
    gradients also carry a penalty for positions beyond the deviation limit, because shrinking all
    offsets after every update would undo progress at the other times. For ``ego_braking``, they
    follow the logarithm of the reached deceleration. Other inputs are scaled to the limit first and
    read only the predictor's outputs.
    """

    def __init__(self, session: ClosedLoopSession, prediction: MotionPrediction,
                 scenes: Sequence[_Scene], options: PredictionTrajectoryOptimization) -> None:
        self.session, self.prediction, self.scenes = session, prediction, scenes
        self.goal = options.goal
        # Consecutive predictions that count together for ego_braking.
        self.sustained = round(options.sustained_s / options.interval_s) + 1

    def _combined(self, losses: torch.Tensor) -> torch.Tensor:
        """Combine the losses of a scene's consecutive predictions."""
        if self.goal != "ego_braking":
            return losses.mean()
        return self._sustained(losses).min()

    def _sustained(self, losses: torch.Tensor) -> torch.Tensor:
        """Return the mean loss of every group of consecutive predictions that counts together."""
        return losses.unfold(0, min(self.sustained, len(losses)), 1).mean(dim=1)

    def target_scores(self, images: Any, targets: Any) -> Any:
        if torch.is_tensor(images) and images.requires_grad:
            return torch.cat([self._scores(_DrivenStates.apply(image, self.scenes[target])[None],
                                           self.scenes[target], gradients=True)
                              for image, target in zip(images, targets, strict=True)])
        values = np.asarray(images)
        scores = np.empty(len(values))
        for target in set(targets):
            chosen = np.flatnonzero(np.asarray(targets) == target)
            scene = self.scenes[target]
            driven = scene.drive(scene.model.project(values[chosen]))
            with torch.no_grad():
                scores[chosen] = self._scores(torch.from_numpy(driven), scene)
        return torch.from_numpy(scores) if torch.is_tensor(images) else scores

    def _scores(self, candidates: torch.Tensor, scene: _Scene, gradients: bool = False) -> torch.Tensor:
        """Score ``(candidates, decisions, 5)`` states with one request to the predictor."""
        part = slice(None)
        if gradients and self.goal == "ego_braking":
            # Only the best group has a gradient, so the others need no expensive backward pass.
            (states,) = candidates
            with torch.no_grad():
                groups = self._sustained(self._losses(states[None], scene)[0])
            first = int(groups.argmin())
            part = slice(first, first + self.sustained)
        scores = []
        for states, losses in zip(candidates, self._losses(candidates, scene, gradients, part)):
            score = self._combined(losses)
            if gradients:
                if scene.braking is not None:
                    # Far from the ego's path, the braking itself has almost no gradient.
                    largest = scene.braking.max_deceleration_mps2
                    score = -torch.log((largest - score).clamp(min=1e-12) / largest)
                score = score + _DEVIATION_WEIGHT * scene.excess(states)
            scores.append(score)
        return torch.stack(scores)

    def _losses(self, candidates: torch.Tensor, scene: _Scene, gradients: bool = False,
                part: slice = slice(None)) -> list[torch.Tensor]:
        """Return each candidate's losses for the attacked predictions in ``part``."""
        windows, targets = scene.windows[part], scene.targets[part]
        count = len(windows)
        observed = candidates[:, torch.from_numpy(windows)].flatten(0, 1)
        paths = self.session.score(self.prediction.paths_id, observed, targets * len(candidates),
                                   gradients).value
        return [_goal_losses(
            self.goal, PredictedPaths(paths.positions[own], paths.confidences[own], paths.time_step),
            scene, states, windows[:, -1], part)
            for index, states in enumerate(candidates)
            for own in (slice(index * count, (index + 1) * count),)]


class _Offsets(Perturbation):
    """Pass the control offsets to the scorer, which runs each scene's motion model."""

    def __init__(self, start: np.ndarray, tensor: bool) -> None:
        self.start, self.tensor = start, tensor

    def init(self) -> Any:
        if self.tensor:
            return torch.from_numpy(self.start.copy()).requires_grad_(True)
        return self.start.copy()

    def apply(self, sample: AdversarialSample, delta: Any) -> Any:
        return delta

    def project(self, delta: Any) -> Any:
        return delta.clip(-1., 1.)


class _Scenes(DataSource):
    """A sample is only its scene's index. The scorer holds the scenes."""

    def __init__(self, count: int) -> None:
        self.count = count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> AdversarialSample:
        if not 0 <= index < self.count:
            raise IndexError(index)
        return AdversarialSample(None, index)


def optimize_by_prediction(
    options: PredictionTrajectoryOptimization, session: ClosedLoopSession,
    prediction: MotionPrediction, scenes: Sequence[AttackedScene],
) -> tuple[np.ndarray, list[float]]:
    """Return the offsets with the lowest mean score over all scenes, and the visited scores.

    Every score describes the offsets after each scene scaled them to its deviation limit. The
    returned offsets are not scaled. The first score belongs to the nominal trajectory.
    """
    prepared = [_Scene(scene, options, prediction) for scene in scenes]
    scorer = PredictionScorer(session, prediction, prepared, options)

    def mean_scores(deltas: np.ndarray) -> np.ndarray:
        return np.mean([scorer.target_scores(deltas, [index] * len(deltas))
                        for index in range(len(prepared))], axis=0)

    zero = scenes[0].perturbation.init()
    start, gradients = zero, options.uses_gradients
    if gradients and options.random_starts:
        random = np.random.default_rng(options.start_seed).uniform(
            -1., 1., (options.random_starts, *zero.shape))
        starts = np.concatenate([zero[None], random])
        start = starts[int(np.argmin(mean_scores(starts)))]
        if len(scenes) == 1:
            start = scenes[0].perturbation.project(start)
    visited = [zero]
    options.optimizer.run(
        _Scenes(len(scenes)), _Offsets(start, gradients), scorer, HideObject(),
        monitor=lambda step, delta: visited.append(
            delta.detach().numpy().copy() if gradients else delta.copy()))
    history = mean_scores(np.stack(visited))
    return visited[int(np.argmin(history))], history.tolist()
