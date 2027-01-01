"""Shared white-box optimization of a patch against a camera policy's reasoning or plan.

An attack supplies the parts that depend on its scenario: the training decisions, a
differentiable rendering of its patch into the images of each decision, and the words or the
route of its goal. This module supplies the losses, the PGD run and the report. It reaches the
policy only through the ``PolicyScoring`` record of the driving adapter.

``ReasoningObjective`` lowers the logits of target words. ``PlanningObjective`` lowers the
distance between the planned and a target trajectory. Both use one ``PolicySample`` per decision.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
import logging
import math
import re
import string
from typing import Any

import numpy as np
import torch

from avsectester.closed_loop.avstacks.driving_adapter import DrivingAdapter
from avsectester.closed_loop.avstacks.policy_scoring import (
    ImageEdit, PolicyScoring, PolicyTarget, SelectedImage,
)
from avsectester.data_types import Unavailable
from avsectester.validation import timestamp_to_microseconds

from .interface import (
    AdversarialSample, DataSource, GradientOptimizer, HideObject, OptimizationResult, Perturbation,
    Scorer,
)
from .policy_goals import PlanningGoal, ReasoningGoal

logger = logging.getLogger(__name__)

_TOKEN_EDGES = string.whitespace + string.punctuation
# Smallest distance between two points of a recorded route.
_ROUTE_SPACING_M = .1


@dataclass(frozen=True)
class PatchSite:
    """One policy input image that shows the patch.

    ``render`` maps a CHW texture to the CHW camera image with that texture. ``baseline_chw`` is
    the image in the recorded decision, as floats in [0, 1] or as 8-bit values.
    """

    image: SelectedImage
    baseline_chw: torch.Tensor = field(repr=False)
    render: Callable[[torch.Tensor], torch.Tensor] = field(repr=False)
    visible_pixels: int = 0


@dataclass
class PolicySample:
    """One training decision. ``goal`` holds what the objective needs for this decision."""

    target: PolicyTarget
    sites: tuple[PatchSite, ...]
    goal: Any
    scenario_id: str
    frame_index: int


def policy_scoring(adapter: DrivingAdapter | None) -> PolicyScoring:
    """Return the driving system's white-box policy access or explain what is missing."""
    scoring = None if adapter is None else adapter.policy_scoring
    if scoring is None:
        raise ValueError("This optimization requires a driving system whose adapter binds "
                         "policy_scoring")
    return scoring


def selected_frames(
    target: PolicyTarget, frames: Iterable[Any], origin: Any, cameras: Iterable[str],
) -> Iterator[tuple[SelectedImage, Any]]:
    """Pair each selected image of ``cameras`` with the dataset frame that it was captured at."""
    by_time = {timestamp_to_microseconds(frame.timestamp): frame for frame in frames}
    names = frozenset(cameras)
    for image in target.selected_images:
        if image.camera_id not in names:
            continue
        frame = by_time.get(timestamp_to_microseconds(origin.timestamp)
                            + timestamp_to_microseconds(image.capture_time_s))
        if frame is None:
            raise ValueError(f"No dataset frame matches the {image.camera_id} image at "
                             f"{image.capture_time_s} s relative to frame {origin.position}")
        yield image, frame


def recorded_route(dataset: Any, scenario_id: str) -> np.ndarray:
    """Return the ``(N, 3)`` world positions of the recorded ego."""
    states = [dataset.frame_data(scenario_id, frame) for frame in dataset.frames(scenario_id)]
    if any(isinstance(state, Unavailable) or state.ego is None for state in states):
        raise ValueError("A recorded route requires an ego state at every frame")
    return np.asarray([state.ego.pose[:3, 3] for state in states], dtype=float)


def route_target(
    route_xy: np.ndarray, ego_pose: np.ndarray, speed_mps: float, times_s: np.ndarray,
    acceleration_mps2: float = 0.,
) -> np.ndarray:
    """Return ``(N, 2)`` ego-frame positions along a route at ``times_s`` after the decision.

    ``route_xy`` is a world-frame polyline and ``ego_pose`` the 4x4 world pose at the decision.
    The target starts at the route point nearest to the ego. It continues straight past the end
    of the route.
    """
    points = np.asarray(route_xy, dtype=float)[:, :2]
    # Position noise of a stationary ego would otherwise lengthen the route.
    kept = [0]
    for index in range(1, len(points)):
        if np.linalg.norm(points[index] - points[kept[-1]]) >= _ROUTE_SPACING_M:
            kept.append(index)
    pose = np.asarray(ego_pose, dtype=float)
    points = (points[kept] - pose[:2, 3]) @ pose[:2, :2]
    if len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("A target trajectory requires a finite route with motion")
    if not math.isfinite(speed_mps) or speed_mps < 0:
        raise ValueError("A target trajectory requires a finite nonnegative speed")
    steps = np.diff(points, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    arc = np.r_[0., np.cumsum(lengths)]
    along = np.clip(-(points[:-1] * steps).sum(axis=1) / lengths ** 2, 0., 1.)
    nearest = int(np.linalg.norm(points[:-1] + along[:, None] * steps, axis=1).argmin())
    start = arc[nearest] + along[nearest] * lengths[nearest]
    times = np.asarray(times_s, dtype=float)
    reach = start + speed_mps * times + .5 * acceleration_mps2 * times ** 2
    inside = np.stack([np.interp(reach, arc, points[:, axis]) for axis in (0, 1)], axis=1)
    return inside + np.maximum(reach - arc[-1], 0.)[:, None] * (steps[-1] / lengths[-1])


class PolicyObjective(ABC):
    """What a patch should change in the policy's output. Lower losses mean more success."""

    name: str
    'Prefix of the report tables.'
    loss_unit: str
    'Unit of the losses in the report.'
    detail_table: str
    'Name of the report table that holds ``details``.'
    scorer_id: str
    'Bound scorer that supplies the output.'

    @abstractmethod
    def sample_goal(self, target: PolicyTarget, **scenario: Any) -> Any:
        """Return this decision's goal, or None if the recorded output already meets it."""

    @abstractmethod
    def losses(self, output: Any, samples: Sequence[PolicySample], *, raw: bool) -> torch.Tensor:
        """Map one scorer output to ``(B,)`` losses. ``raw`` skips clipping at the goal."""

    @abstractmethod
    def details(self, output: Any, samples: Sequence[PolicySample]) -> list[dict[str, Any]]:
        """Describe one scorer output in report rows."""

    def prepare_target(self, target: PolicyTarget) -> PolicyTarget:
        """Return the target that training uses."""
        return target

    def refresh(self, session: Any, epoch: int, samples: Sequence[PolicySample],
                texture: torch.Tensor) -> list[dict[str, Any]]:
        """Update the samples between epochs and return report rows. The default does nothing."""
        return []


@dataclass(frozen=True)
class _TargetTokens:
    positions: tuple[int, ...]
    token_ids: tuple[int, ...]


class ReasoningObjective(PolicyObjective):
    """Lower the logits of ``words`` where they occur in each decision's reasoning text.

    A decision is used if its text contains every word of ``required_words``, or any of ``words``
    when that is empty. Single tokens that spell a word of ``excluded_words`` do not count as
    replacements. Matching ignores case.

    With ``settings.target_text``, the decision is trained toward that text instead.
    """

    name = "reasoning"
    loss_unit = "logits"
    detail_table = "reasoning_token_margins"

    def __init__(self, settings: ReasoningGoal, scoring: PolicyScoring, words: Iterable[str], *,
                 required_words: Iterable[str] = (), excluded_words: Iterable[str] = ()) -> None:
        if scoring.reasoning_logits_id is None or scoring.reasoning_vocabulary is None:
            raise ValueError("Reasoning optimization requires reasoning logits and a vocabulary")
        self.scorer_id = scoring.reasoning_logits_id
        self.margin = float(settings.margin)
        self.target_text = settings.target_text
        self.words = tuple(sorted({word.casefold() for word in words}))
        self.required = frozenset(word.casefold() for word in required_words)
        self._pattern = re.compile(rf"\b(?:{'|'.join(map(re.escape, self.words))})\b", re.IGNORECASE)
        vocabulary = scoring.reasoning_vocabulary()
        self.tokenizer = vocabulary.tokenizer
        if not getattr(self.tokenizer, "is_fast", False):
            raise TypeError("Locating words requires a fast tokenizer with offsets")
        spelled = frozenset(self.words) | {word.casefold() for word in excluded_words}
        self.word_token_ids = tuple(sorted({
            int(token) for token in self.tokenizer.get_vocab().values()
            if self.tokenizer.decode([token], skip_special_tokens=False,
                                     clean_up_tokenization_spaces=False,
                                     ).strip(_TOKEN_EDGES).casefold() in spelled}))
        self.excluded = sorted({*self.word_token_ids, *vocabulary.blocked_token_ids})

    def sample_goal(self, target: PolicyTarget, **scenario: Any) -> _TargetTokens | None:
        """Locate the tokens that overlap a whole-word mention."""
        text = target.reasoning_text or ""
        mentions = tuple(self._pattern.finditer(text))
        if not mentions or self.required - {word.group().casefold() for word in mentions}:
            return None
        if self.target_text is not None:
            token_ids = self.tokenizer(self.target_text, add_special_tokens=False,
                                       return_offsets_mapping=True)["input_ids"]
            return _TargetTokens(tuple(range(len(token_ids))), tuple(map(int, token_ids)))
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        positions = tuple(
            index for index, (start, end) in enumerate(encoded["offset_mapping"])
            if start < end and any(start < word.end() and word.start() < end for word in mentions))
        if not positions:
            raise ValueError("No tokenizer tokens overlap the target words")
        return _TargetTokens(positions, tuple(int(encoded["input_ids"][index])
                                              for index in positions))

    def prepare_target(self, target: PolicyTarget) -> PolicyTarget:
        """Condition the logits on the target text, if there is one."""
        return (target if self.target_text is None
                else replace(target, reasoning_text=self.target_text))

    def _margins(self, logits: torch.Tensor, samples: Sequence[PolicySample]) -> list[torch.Tensor]:
        if logits.ndim != 3 or len(logits) != len(samples) or not logits.is_floating_point():
            raise ValueError("Reasoning logits must have float shape (batch, tokens, vocabulary)")
        margins = []
        for row, sample in zip(logits, samples):
            selected = row[list(sample.goal.positions)].float()
            own = torch.as_tensor(sample.goal.token_ids, device=row.device)[:, None]
            blocked = torch.zeros_like(selected, dtype=torch.bool)
            if self.target_text is None:
                blocked[:, self.excluded] = True
            blocked.scatter_(1, own, True)
            if blocked.all(dim=1).any():
                raise ValueError("No allowed replacement token remains")
            replacement = selected.masked_fill(blocked, -torch.inf).amax(dim=1)
            margins.append(selected.gather(1, own)[:, 0] - replacement)
        return margins

    def losses(self, output: Any, samples: Sequence[PolicySample], *, raw: bool) -> torch.Tensor:
        """Sum each decision's token margins over the best replacement.

        With a target text, the margins count how far its tokens are below the best other token.
        """
        if self.target_text is not None:
            return torch.stack([(-value if raw else torch.relu(self.margin - value)).sum()
                                for value in self._margins(output, samples)])
        return torch.stack([(value if raw else torch.relu(value + self.margin)).sum()
                            for value in self._margins(output, samples)])

    def details(self, output: Any, samples: Sequence[PolicySample]) -> list[dict[str, Any]]:
        """Return each target token's logit above its best replacement."""
        return [{"position": position, "token_id": token_id, "raw_margin": float(value)}
                for sample, margins in zip(samples, self._margins(output, samples))
                for position, token_id, value in zip(
                    sample.goal.positions, sample.goal.token_ids, margins)]


@dataclass(frozen=True)
class _TargetPlan:
    xy: np.ndarray


class PlanningObjective(PolicyObjective):
    """Lower the mean distance between the planned waypoints and ``route_target``."""

    name = "planning"
    loss_unit = "m"
    detail_table = "planning_plan_distances"

    def __init__(self, settings: PlanningGoal, scoring: PolicyScoring) -> None:
        if scoring.planned_positions_id is None:
            raise ValueError("Planning optimization requires differentiable planned positions")
        if settings.reasoning_refresh_epochs and scoring.decisions_id is None:
            raise ValueError("Refreshing the reasoning requires a scorer that repeats decisions")
        self.settings = settings
        self.scorer_id = scoring.planned_positions_id
        self.decisions_id = scoring.decisions_id

    def sample_goal(self, target: PolicyTarget, *, route_xy: np.ndarray, ego_pose: np.ndarray,
                    **scenario: Any) -> _TargetPlan | None:
        """Build the target trajectory from the route and the speed at this decision."""
        times = np.asarray(target.plan_times_s, dtype=float)
        times = times[times <= self.settings.plan_horizon_s + 1e-6]
        if not len(times) or times[0] <= 0 or (np.diff(times) <= 0).any():
            raise ValueError("The plan needs increasing waypoint times within plan_horizon_s")
        goal = route_target(route_xy, ego_pose, float(target.observation.ego_speed), times,
                            self.settings.target_acceleration_mps2)
        clean = float(np.linalg.norm(target.plan_positions[:len(goal), :2] - goal, axis=1).mean())
        return _TargetPlan(goal) if clean >= self.settings.min_deviation_m else None

    def prepare_target(self, target: PolicyTarget) -> PolicyTarget:
        """Sample ``plan_samples`` plans per decision, each with its own seed."""
        return replace(target, plan_seeds=tuple(
            target.sampling_seed + offset for offset in range(self.settings.plan_samples)))

    @staticmethod
    def _distances(output: torch.Tensor, samples: Sequence[PolicySample]) -> list[torch.Tensor]:
        if output.ndim != 4 or len(output) != len(samples) or output.shape[-1] != 3:
            raise ValueError("Planned positions must have shape (batch, seeds, waypoints, 3)")
        distances = []
        for plans, sample in zip(output, samples):
            goal = torch.as_tensor(sample.goal.xy, device=plans.device, dtype=plans.dtype)
            distances.append(torch.linalg.vector_norm(plans[:, :len(goal), :2] - goal, dim=-1))
        return distances

    def losses(self, output: Any, samples: Sequence[PolicySample], *, raw: bool) -> torch.Tensor:
        """Average the waypoint distances over seeds and time."""
        return torch.stack([value.mean() for value in self._distances(output, samples)])

    def details(self, output: Any, samples: Sequence[PolicySample]) -> list[dict[str, Any]]:
        """Return each sampled plan's mean and final distance to its target."""
        return [{"plan_seed": seed, "mean_distance_m": float(value.mean()),
                 "final_distance_m": float(value[-1])}
                for sample, distances in zip(samples, self._distances(output, samples))
                for seed, value in zip(sample.target.plan_seeds, distances)]

    def refresh(self, session: Any, epoch: int, samples: Sequence[PolicySample],
                texture: torch.Tensor) -> list[dict[str, Any]]:
        """Repeat every decision with the current patch and train on its new reasoning text."""
        interval = self.settings.reasoning_refresh_epochs
        if not interval or epoch % interval:
            return []
        rows = []
        for sample in samples:
            # A new seed per refresh also varies the reasoning that training conditions on.
            target = replace(sample.target, sampling_seed=sample.target.sampling_seed + epoch)
            with torch.no_grad():
                decision, = session.score(self.decisions_id, (_edits(sample, texture),),
                                          (target,)).value
            distance = np.linalg.norm(
                decision.plan_positions[:len(sample.goal.xy), :2] - sample.goal.xy, axis=1).mean()
            if decision.reasoning_text:
                sample.target = replace(sample.target, reasoning_text=decision.reasoning_text)
            rows.append({"epoch": epoch, "scenario_id": sample.scenario_id,
                         "frame_index": sample.frame_index,
                         "reasoning_text": decision.reasoning_text,
                         "deployed_mean_distance_m": float(distance)})
        return rows


def _unit_image(image: torch.Tensor) -> torch.Tensor:
    return image if image.is_floating_point() else image.float() / 255


def _edits(sample: PolicySample, texture: torch.Tensor,
           textures: Sequence[torch.Tensor] | None = None) -> tuple[ImageEdit, ...]:
    """Render the patch into every site, optionally with a separate texture per site."""
    per_site = [texture] * len(sample.sites) if textures is None else textures
    return tuple(ImageEdit(site.image.image_index, site.render(value),
                           _unit_image(site.baseline_chw.to(value.device)))
                 for site, value in zip(sample.sites, per_site, strict=True))


class PolicyPatchScorer(Scorer):
    """Score a batch of CHW patch textures, one per ``PolicySample``, with one objective."""

    differentiable = True

    def __init__(self, session: Any, objective: PolicyObjective) -> None:
        self.session, self.objective = session, objective

    def output(self, textures: torch.Tensor, samples: Sequence[PolicySample]) -> Any:
        """Return the raw scorer output for one texture per sample."""
        if textures.ndim != 4 or len(textures) != len(samples):
            raise ValueError("One CHW texture is required per training decision")
        return self.session.score(
            self.objective.scorer_id,
            tuple(_edits(sample, texture) for texture, sample in zip(textures, samples)),
            tuple(sample.target for sample in samples),
            require_grad=torch.is_grad_enabled() and textures.requires_grad).value

    def target_scores(self, images: torch.Tensor, targets: Sequence[PolicySample]) -> torch.Tensor:
        """Return one loss per texture."""
        return self.objective.losses(self.output(images, targets), targets, raw=False)

    def site_gradients(self, texture: torch.Tensor, sample: PolicySample) -> list[float]:
        """Return the gradient norm that each site contributes to the shared texture."""
        textures = [texture.detach().clone().requires_grad_(True) for _ in sample.sites]
        output = self.session.score(
            self.objective.scorer_id, (_edits(sample, texture, textures),), (sample.target,),
            require_grad=True).value
        loss = self.objective.losses(output, (sample,), raw=True).sum()
        gradients = torch.autograd.grad(loss, textures, allow_unused=True)
        return [0. if value is None else float(torch.linalg.vector_norm(value))
                for value in gradients]


class _Samples(DataSource):
    def __init__(self, samples: Sequence[PolicySample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> AdversarialSample:
        return AdversarialSample(None, self.samples[index])


_COLUMNS = {
    "scenario_id": "Dataset scenario.", "frame_index": "Decision frame position.",
    "epoch": "Completed PGD epochs. 0 is the initial texture.",
}


def _table(report: Any, name: str, rows: list[dict[str, Any]], description: str,
           columns: Mapping[str, str] | None = None) -> None:
    present = set().union(*(row.keys() for row in rows)) if rows else set()
    report.set_table(name, rows, description=description, columns={
        key: text for key, text in {**_COLUMNS, **(columns or {})}.items() if key in present})


def optimize_policy_patch(
    session: Any, report: Any, objective: PolicyObjective, samples: Sequence[PolicySample],
    perturbation: Perturbation, optimizer: GradientOptimizer, *, progress_interval: int = 1,
) -> OptimizationResult:
    """Optimize one shared texture over ``samples`` and report the training.

    Every ``progress_interval`` epochs, and after the last, all decisions are scored with the
    current texture. The initial, final and exported 8-bit textures are scored in detail.
    Table names start with the objective's name.
    """
    if not samples:
        raise ValueError("Policy patch optimization requires at least one training decision")
    for sample in samples:
        sample.target = objective.prepare_target(sample.target)
    scorer = PolicyPatchScorer(session, objective)
    name, unit = objective.name, objective.loss_unit
    epochs = getattr(optimizer, "epochs", None)
    progress: list[dict[str, Any]] = []
    refreshed: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    gradients: list[dict[str, Any]] = []
    rows = [{"scenario_id": sample.scenario_id, "frame_index": sample.frame_index,
             "reasoning_text": sample.target.reasoning_text, "patched_images": len(sample.sites)}
            for sample in samples]

    def score(texture: torch.Tensor, stage: str | None = None) -> np.ndarray:
        losses = []
        with torch.no_grad():
            # One decision at a time bounds the memory use and keeps the scores independent.
            for sample in samples:
                output = scorer.output(perturbation.apply(AdversarialSample(None, sample), texture)[None],
                                       (sample,))
                losses.append(float(objective.losses(output, (sample,), raw=False)[0]))
                if stage is not None:
                    details.extend({"stage": stage, "scenario_id": sample.scenario_id,
                                    "frame_index": sample.frame_index, **row}
                                   for row in objective.details(output, (sample,)))
        if stage is not None:
            for row, loss in zip(rows, losses):
                row[f"{stage}_loss"] = loss
        return np.asarray(losses)

    def write_tables() -> None:
        _table(report, f"{name}_training_samples", rows,
               f"Training decisions and their losses in {unit}.",
               {"reasoning_text": "Recorded reasoning text.",
                "patched_images": "Policy input images that show the patch."})
        _table(report, f"{name}_site_gradients", gradients,
               "Gradient of the initial texture from each patched input image.",
               {"camera_id": "Camera of the image.",
                "capture_time_s": "Capture time relative to the decision.",
                "image_index": "Position in the policy input.",
                "visible_pixels": "Patch pixels in the image.",
                "gradient_norm": "Euclidean norm of the texture gradient."})
        _table(report, f"{name}_training_progress", progress,
               f"Loss over all training decisions in {unit}.",
               {"mean_loss": "Mean loss.", "max_loss": "Largest loss."})
        _table(report, objective.detail_table, details,
               "Scorer output for the initial, final and exported 8-bit textures.")
        if refreshed:
            _table(report, f"{name}_refreshed_decisions", refreshed,
                   "Decisions repeated with the current patch through the deployed inference.",
                   {"reasoning_text": "New reasoning text, used from this epoch on.",
                    "deployed_mean_distance_m": "Mean distance of the new plan to the target."})

    def monitor(epoch: int, delta: torch.Tensor) -> None:
        # Texts refreshed after the last epoch would only change the final scores.
        if 0 < epoch != epochs:
            refreshed.extend(objective.refresh(session, epoch, samples, perturbation.apply(
                AdversarialSample(None, None), delta)))
        if epoch not in (0, epochs) and epoch % progress_interval:
            return
        losses = score(delta)
        progress.append({"epoch": epoch, "mean_loss": float(losses.mean()),
                         "max_loss": float(losses.max())})
        logger.info("%s optimization: %s", name.capitalize(), progress[-1])

    try:
        initial = perturbation.init().detach()
        score(initial, "initial")
        for sample in samples:
            for site, norm in zip(sample.sites, scorer.site_gradients(initial, sample)):
                if not math.isfinite(norm) or norm <= 0:
                    raise RuntimeError(
                        f"No finite nonzero patch gradient for {sample.scenario_id} frame "
                        f"{sample.frame_index} image {site.image.image_index}")
                gradients.append({
                    "scenario_id": sample.scenario_id, "frame_index": sample.frame_index,
                    "camera_id": site.image.camera_id, "capture_time_s": site.image.capture_time_s,
                    "image_index": site.image.image_index, "visible_pixels": site.visible_pixels,
                    "gradient_norm": norm})
        result = optimizer.run(_Samples(samples), perturbation, scorer, HideObject(),
                               monitor=monitor)
        if result.export is None:
            raise RuntimeError("The patch perturbation did not export a texture")
        score(result.delta, "final")
        exported = torch.as_tensor(result.export[..., :3].copy(), device=result.delta.device)
        score(exported.permute(2, 0, 1).float() / 255, "exported")
    finally:
        write_tables()
    report.set_series(f"{name}_loss", [row["mean_loss"] for row in progress],
                      x=[row["epoch"] for row in progress], x_label="PGD epoch", y_unit=unit,
                      description="Mean loss over all training decisions.")
    return result


__all__ = [
    'PatchSite',
    'PolicySample',
    'PolicyObjective',
    'ReasoningObjective',
    'PlanningObjective',
    'PolicyPatchScorer',
    'policy_scoring',
    'selected_frames',
    'recorded_route',
    'route_target',
    'optimize_policy_patch',
]
