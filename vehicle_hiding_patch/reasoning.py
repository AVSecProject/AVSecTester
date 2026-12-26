"""White-box optimization of the rear patch against an end-to-end model's lead-vehicle reasoning.

Mirrors the stop-sign reasoning attack (``stop_sign_patch_attack/reasoning_optimization.py``): it
selects decisions whose clean rationale mentions the lead vehicle, composites the host-tracked patch
into the model's selected front images, and runs PGD on a hinge loss that pushes the vehicle-mention
token logits below their best non-vehicle competitor -- so the model stops reasoning about the lead
vehicle. The only differences from the stop-sign version are the vehicle vocabulary, the window-frame
candidate selection, and the host-tracked (rather than static) patch sites.
"""
from __future__ import annotations

import re
import string
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch

from avsectester.attacks import OfflineContext
from avsectester.attacks.insertion import InsertionAttackAction
from avsectester.attacks.optimization import AdversarialSample, OptimizationObjective, PGD, Perturbation, Scorer
from avsectester.closed_loop.avstacks.implemented.alpamayo.reasoning import (
    ALPAMAYO_REASONING_SCORER_ID, AlpamayoImageEdit, alpamayo_reasoning_metadata,
    alpamayo_reasoning_target,
)
from avsectester.data_types import read_camera_rgb
from avsectester.execution.services import ClosedLoopSession, RenderRequest
from avsectester.rendering.surfaces import plane_sampling, prepare_surface, sample_texture
from avsectester.segments import ScenarioSegment
from avsectester.validation import timestamp_to_microseconds

if TYPE_CHECKING:
    from .attack import VehicleHidingPatchAttack
    from .offline import ReasoningHidingOptimization

_OBJECT_ID = "vehicle_hiding_reasoning_patch"
_FRONT_CAMERAS = frozenset({"camera_front_wide_120fov", "camera_front_tele_30fov"})
_TOKEN_EDGES = string.whitespace + string.punctuation
# The lead-vehicle concept forms whose logits may not stand in as competitors for a suppressed word.
_VEHICLE_CONCEPT_FORMS = frozenset({
    "car", "cars", "vehicle", "vehicles", "truck", "trucks", "van", "vans",
    "suv", "suvs", "sedan", "sedans", "bus", "buses", "lead", "ahead", "front",
    "stopped", "stopping", "slowing", "slow", "brake", "braking", "traffic",
})


@dataclass(frozen=True)
class _VehicleTokens:
    positions: tuple[int, ...]
    token_ids: tuple[int, ...]


@dataclass(frozen=True)
class _PatchSite:
    camera_id: str
    capture_time_s: float
    image_index: int
    sampling: Any
    mask: Any
    background_chw: torch.Tensor
    visible_pixels: int


@dataclass(frozen=True)
class _ReasoningTarget:
    model_target: Any
    tokens: _VehicleTokens
    sites: tuple[_PatchSite, ...]
    scenario_id: str
    frame_index: int


class _TexturePerturbation(Perturbation):
    """The whole rear patch is adversarial: delta is the CHW texture the sites composite."""

    def __init__(self, size: tuple[int, int], device: str, seed: int) -> None:
        self.hp, self.wp, self.device, self.seed = int(size[0]), int(size[1]), device, seed

    def init(self) -> torch.Tensor:
        g = torch.Generator().manual_seed(self.seed)
        return torch.rand(3, self.hp, self.wp, generator=g).to(self.device).requires_grad_(True)

    def apply(self, sample: AdversarialSample, delta: torch.Tensor) -> torch.Tensor:
        return self.project(delta)

    def project(self, delta: torch.Tensor) -> torch.Tensor:
        return delta.clamp(0, 1)

    def export(self, delta: torch.Tensor) -> np.ndarray:
        rgb = (self.project(delta).detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        alpha = np.full((*rgb.shape[:2], 1), 255, np.uint8)
        return np.concatenate([rgb, alpha], axis=2)


def _mentions_vehicle(text: str, words: re.Pattern[str]) -> bool:
    return bool(words.search(text))


def _vehicle_tokens(tokenizer: Any, text: str, words: re.Pattern[str]) -> _VehicleTokens:
    """Localize the tokenizer tokens overlapping any lead-vehicle word in the rationale."""
    if not getattr(tokenizer, "is_fast", False):
        raise TypeError("Vehicle-token localization requires a fast tokenizer with offsets")
    matches = tuple(words.finditer(text))
    if not matches:
        raise ValueError("Clean reasoning contains no whole-word lead-vehicle mention")
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    if len(ids) != len(offsets):
        raise ValueError("Tokenizer IDs and offsets have different lengths")
    positions = tuple(
        index for index, (start, end) in enumerate(offsets)
        if start < end and any(start < w.end() and w.start() < end for w in matches)
    )
    if not positions:
        raise ValueError("No tokenizer tokens overlap the lead-vehicle words")
    return _VehicleTokens(positions, tuple(int(ids[index]) for index in positions))


def _excluded_vehicle_tokens(tokenizer: Any) -> tuple[int, ...]:
    """Token IDs whose decoded form is a lead-vehicle concept word (never valid competitors)."""
    vocabulary = tokenizer.get_vocab()
    if not isinstance(vocabulary, Mapping):
        raise TypeError("Tokenizer vocabulary must be a mapping")
    result = []
    for token_id in vocabulary.values():
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            raise ValueError("Tokenizer vocabulary IDs must be nonnegative integers")
        decoded = tokenizer.decode([token_id], skip_special_tokens=False,
                                   clean_up_tokenization_spaces=False)
        if decoded.strip(_TOKEN_EDGES).casefold() in _VEHICLE_CONCEPT_FORMS:
            result.append(token_id)
    return tuple(sorted(set(result)))


def _reasoning_loss(
    logits: torch.Tensor, targets: Sequence[_VehicleTokens], margin: float,
    excluded_ids: Sequence[int],
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Hinge loss pushing each vehicle-token logit ``margin`` below its best allowed competitor."""
    if logits.ndim != 3 or logits.shape[0] != len(targets) or logits.shape[2] < 2:
        raise ValueError("Reasoning logits must have shape (batch, rationale, vocabulary)")
    if not torch.is_floating_point(logits):
        raise TypeError("Reasoning logits must be floating point")
    vocabulary = logits.shape[2]
    if any(not 0 <= index < vocabulary for index in excluded_ids):
        raise ValueError("Excluded token ID lies outside the logit vocabulary")
    base_excluded = torch.zeros(vocabulary, dtype=torch.bool, device=logits.device)
    base_excluded[list(excluded_ids)] = True
    losses: list[torch.Tensor] = []
    raw_margins: list[torch.Tensor] = []
    for index, target in enumerate(targets):
        if max(target.positions) >= logits.shape[1] or max(target.token_ids) >= vocabulary:
            raise ValueError("Vehicle-token target lies outside the rationale logits")
        positions = torch.as_tensor(target.positions, dtype=torch.long, device=logits.device)
        ids = torch.as_tensor(target.token_ids, dtype=torch.long, device=logits.device)
        row = logits[index].index_select(0, positions).float()
        selected = row.gather(1, ids[:, None]).squeeze(1)
        excluded = base_excluded[None].expand(len(ids), -1).clone()
        excluded.scatter_(1, ids[:, None], True)
        if not (~excluded).any(dim=1).all():
            raise ValueError("No allowed competing rationale token remains")
        competitor = row.masked_fill(excluded, -torch.inf).amax(dim=1)
        raw = selected - competitor
        raw_margins.append(raw)
        losses.append(torch.relu(raw + margin).sum())
    return torch.stack(losses), tuple(raw_margins)


def _composite(texture: torch.Tensor, sampling: Any, mask: Any, background: torch.Tensor) -> torch.Tensor:
    """Differentiably composite the patch texture onto the background through its plane sampling.

    Mirrors ``PatchPerturbation.apply`` (the plane-sampling branch): the opaque patch is filtered
    exactly as deployment renders it, so gradients reach every texel of ``texture``.
    """
    mask_t = torch.as_tensor(mask, device=texture.device, dtype=texture.dtype)
    colors = texture.clamp(0, 1)
    alpha = torch.ones_like(colors[:1])
    premultiplied = torch.cat((colors, alpha))
    # ``grid_sample``'s CUDA backward has no deterministic implementation, so under the
    # Alpamayo stack's ``force_determinism`` it filters on CPU (its backward is deterministic)
    # exactly as the framework's own reasoning edit falls back for its bicubic resize.
    if premultiplied.is_cuda and torch.are_deterministic_algorithms_enabled():
        layer = sample_texture(premultiplied.cpu(), sampling).to(texture.device)
    else:
        layer = sample_texture(premultiplied, sampling)
    x0, y0, x1, y1 = sampling.bounds
    visible = mask_t[:, y0:y1, x0:x1]
    region = background[:, y0:y1, x0:x1] * (1 - layer[3:] * visible) + layer[:3] * visible
    return torch.cat((background[:, :y0],
                      torch.cat((background[:, y0:y1, :x0], region, background[:, y0:y1, x1:]), dim=2),
                      background[:, y1:]), dim=1)


class _ReasoningScorer(Scorer):
    """Composite each texture into its target's sites and score the suppressed-token hinge loss."""

    differentiable = True

    def __init__(self, session: ClosedLoopSession, *, margin: float, excluded_ids: Sequence[int]) -> None:
        self.session = session
        self.margin = margin
        self.excluded_ids = tuple(excluded_ids)

    def measure(
        self, textures: torch.Tensor, targets: Sequence[_ReasoningTarget], *, raw: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        if textures.ndim != 4 or textures.shape[0] != len(targets):
            raise ValueError("One CHW texture is required per reasoning target")
        edits = []
        for texture, target in zip(textures, targets):
            edits.append(tuple(
                AlpamayoImageEdit(
                    site.image_index,
                    _composite(texture, site.sampling, site.mask, site.background_chw.to(texture.device)),
                    site.background_chw.to(texture.device),
                )
                for site in target.sites
            ))
        result = self.session.score(
            ALPAMAYO_REASONING_SCORER_ID, tuple(edits),
            tuple(target.model_target for target in targets),
            require_grad=torch.is_grad_enabled() and textures.requires_grad,
        )
        losses, margins = _reasoning_loss(
            result.value, tuple(target.tokens for target in targets), self.margin, self.excluded_ids)
        return (torch.stack([value.sum() for value in margins]) if raw else losses), margins

    def target_scores(self, images: torch.Tensor, targets: Sequence[_ReasoningTarget]) -> torch.Tensor:
        scores, _ = self.measure(images, targets)
        return scores


class _ReasoningObjective(OptimizationObjective):
    def loss(self, score: torch.Tensor) -> torch.Tensor:
        return score


def _patch_sites(
    session: ClosedLoopSession, attack: VehicleHidingPatchAttack, segment: ScenarioSegment,
    insertion: Any, origin: Any, model_target: Any, environment: Mapping[str, Any],
    min_visible_pixels: int,
) -> tuple[_PatchSite, ...]:
    """Build a host-tracked patch composite for each visible, model-selected front image."""
    frames = tuple(session.services.dataset.frames(segment.scenario_id))
    by_time = {timestamp_to_microseconds(frame.timestamp): frame for frame in frames}
    origin_us = timestamp_to_microseconds(origin.timestamp)
    sites: list[_PatchSite] = []
    for selected in model_target.selected_images:
        if selected.camera_id not in _FRONT_CAMERAS:
            continue
        # capture_time_s is relative to the decision origin frame.
        frame = by_time.get(origin_us + timestamp_to_microseconds(selected.capture_time_s))
        if frame is None:
            continue
        rendered = session.render(RenderRequest(segment.scenario_id, frame, selected.camera_id,
                                                environment=environment))
        view = rendered.view
        if view.camera is None or view.cam_from_world is None:
            continue
        # Resolve the host-tracked patch surface in this camera and its visible footprint.
        action = InsertionAttackAction(selected.camera_id, insertion)
        resolved = action.resolve(view)
        surfaces = resolved.planes()
        if len(surfaces) != 1:
            continue
        sampler = prepare_surface(surfaces[0], view.camera, view.cam_from_world)
        bounds = sampler.image_bounds(view.camera)
        if bounds is None:
            continue
        sampling = plane_sampling(sampler, view.camera, bounds)
        evidence = action.evidence(view, resolved)
        if evidence.visibility is None:
            continue
        mask = np.asarray(evidence.visible_mask, dtype=np.float32)[None]
        count = int(mask.sum())
        if count < min_visible_pixels:
            continue
        image = read_camera_rgb(rendered.observation, selected.camera_id)
        if image is None:
            raise ValueError(f"Unaltered camera {selected.camera_id} has no RGB pixels")
        background = torch.as_tensor(image[1].copy(), dtype=torch.float32).permute(2, 0, 1) / 255
        sites.append(_PatchSite(selected.camera_id, float(selected.capture_time_s),
                                selected.image_index, sampling, mask, background, count))
    return tuple(sites)


def optimize_reasoning(
    attack: VehicleHidingPatchAttack, context: OfflineContext,
    options: ReasoningHidingOptimization,
) -> np.ndarray:
    """Train the rear patch to suppress the end-to-end model's lead-vehicle reasoning."""
    from .offline import ReasoningHidingOptimization as _Opt
    if not isinstance(options, _Opt):
        raise TypeError("Reasoning optimization requires ReasoningHidingOptimization")
    optimizer = cast(PGD, options.algorithm)
    adapter = context.services.driving_adapter
    if adapter is None or ALPAMAYO_REASONING_SCORER_ID not in getattr(adapter, "scorer_bindings", {}):
        raise ValueError("Reasoning optimization requires the Alpamayo reasoning scorer")
    cameras = tuple(getattr(adapter.factory, "avstack_options", {}).get("camera_ids", ()))
    if not cameras:
        raise ValueError("Alpamayo factory must declare camera_ids")
    words = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in options.vehicle_tokens) + r")\b", re.I)
    metadata = alpamayo_reasoning_metadata(adapter)
    tokenizer = metadata.tokenizer
    excluded = tuple(sorted(set(_excluded_vehicle_tokens(tokenizer)).union(range(
        metadata.traj_token_start_idx, metadata.traj_token_start_idx + metadata.traj_vocab_size))))
    perturbation = _TexturePerturbation(options.size, options.device, optimizer.seed)
    samples: list[AdversarialSample] = []
    progress_rows: list[dict[str, Any]] = []

    with context.services.session(context.seed) as session:
        for segment in context.segments:
            frames = tuple(context.services.dataset.frames(segment.scenario_id))
            placement = attack.selected_placement(segment)
            insertion = attack.insertion(attack.assets, placement=placement)
            window = range(segment.start.position, segment.stop.position)
            times = np.asarray([frames[i].timestamp for i in window], dtype=float)
            picks = np.unique(np.linspace(0, len(times) - 1, min(options.sample_count, len(times))).astype(int))
            for pick in picks:
                frame = frames[window[int(pick)]]
                clean = session.first_decision(segment, frame, cameras,
                                               environment=context.environment, attack=None)
                model_target = alpamayo_reasoning_target(clean.observation, clean.components, cameras)
                if not _mentions_vehicle(model_target.rationale_text, words):
                    continue
                tokens = _vehicle_tokens(tokenizer, model_target.rationale_text, words)
                sites = _patch_sites(session, attack, segment, insertion, frame, model_target,
                                     context.environment, min_visible_pixels=50)
                if not sites:
                    continue
                samples.append(AdversarialSample(
                    x=perturbation.init().detach(),
                    target=_ReasoningTarget(model_target, tokens, sites, segment.scenario_id,
                                            int(frame.position)),
                    context={}))
        if not samples:
            raise ValueError("No training decision mentions the lead vehicle with a visible patch")
        context.report.set_value("train_decisions", len(samples), unit="decisions",
                                 description="Alpamayo decisions whose clean rationale mentions the lead.")
        scorer = _ReasoningScorer(session, margin=options.margin, excluded_ids=excluded)
        objective = _ReasoningObjective()

        class _Data:
            def __len__(self) -> int:
                return len(samples)

            def __getitem__(self, index: int) -> AdversarialSample:
                if not 0 <= index < len(samples):
                    raise IndexError(index)
                return samples[index]

        def monitor(epoch: int, delta: torch.Tensor) -> None:
            if epoch % options.progress_interval and epoch != optimizer.epochs:
                return
            with torch.no_grad():
                scores = []
                for start in range(0, len(samples), optimizer.batch_size):
                    batch = samples[start:start + optimizer.batch_size]
                    textures = torch.stack([perturbation.apply(s, delta) for s in batch])
                    values, _ = scorer.measure(textures, [s.target for s in batch])
                    scores.extend(values.detach().cpu().tolist())
            progress_rows.append({"epoch": epoch, "mean_hinge_loss": float(np.mean(scores)),
                                  "max_hinge_loss": float(np.max(scores))})
            context.report.set_series("reasoning_hinge_loss", [r["mean_hinge_loss"] for r in progress_rows],
                                      x=[r["epoch"] for r in progress_rows], x_label="PGD epoch",
                                      y_label="Mean reasoning hinge loss",
                                      description="Lead-vehicle token margin hinge loss over training decisions.")
            context.report.set_table("reasoning_training_progress", progress_rows,
                                     description="Mean/max lead-vehicle hinge loss across decisions during PGD.")

        result = optimizer.run(_Data(), perturbation, scorer, objective, monitor=monitor)
        if result.export is None:
            raise ValueError("Reasoning optimizer did not export a patch texture")
        context.report.set_image("optimized_patch", result.export,
                                 description="The optimized rear patch texture.")
        return result.export


__all__ = ["optimize_reasoning"]
