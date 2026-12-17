# True white-box patch attack on Alpamayo (design)

Status: **implemented** for Alpamayo 1.5. A gradient-based (PGD) stop-sign patch attack that
differentiates through the Alpamayo policy itself, alongside the existing detector-PGD (modular)
and rollout-NES (Alpamayo) attacks. User-facing usage is in
[Stop-sign patch](../examples/stop-sign-patch.md#prepare-the-policy-white-box-attack); this page
keeps the design rationale.

## Why this is possible

Alpamayo 1.5 runs **in-process as PyTorch** (`alpasim_driver` loads
`alpamayo1_5.models.alpamayo1_5.Alpamayo1_5.from_pretrained(...)`), so gradients exist in principle.
The supplied Alpamayo attack is black-box (NES) only because the *public path* is non-differentiable
in two places — both confirmed in the installed source:

1. `AlpamayoBaseModel.predict()` builds `pixel_values` with `self._processor.apply_chat_template(...)`
   on **uint8** images, under `@torch.no_grad()`.
2. The real forward `Alpamayo1_5.sample_trajectories_from_data_with_vlm_rollout` uses
   `self.vlm.generate(...)` (discrete autoregressive sampling) and `self.diffusion.sample(...)`
   (a `@torch.no_grad()` Euler sampler).

A white-box attack replaces that path with a **differentiable surrogate** of the same model — the
approach proven by the CLAP project (`/workspace/nvme/qzzhang/projects/CLAP`, research code we learn
from, not copy): a single VLM **prefill** instead of `generate`, a **grad-enabled** Euler sampler,
then the model's own differentiable trajectory head. The patch found this way is then validated in
the real closed loop (the existing online path, unchanged).

## Verified model entry points (Alpamayo 1.5)

All are real attributes/methods of `Alpamayo1_5` (image path:
`/opt/alpasim/.venv/.../alpamayo1_5/models/alpamayo1_5.py`), reachable as the avstack wrapper's
`self._model`:

- `self.vlm(inputs_embeds=…, attention_mask=…, pixel_values=…, image_grid_thw=…, use_cache=True)`
  → prefill KV cache (differentiable; the ViT inside `vlm` gives `d(KV)/d(pixel_values)`).
- `self.get_input_embeddings()`, `self.fuse_traj_tokens(input_ids, {ego_history_xyz, ego_history_rot})`.
- `self._build_expert_pos_ids_and_attn_mask(...)`, `self.expert(inputs_embeds, position_ids, past_key_values, attention_mask, use_cache=True)`.
- `self.action_in_proj(x, t)`, `self.action_out_proj(h)`, `self.diffusion` (flow matching; `x_dims`, `num_inference_steps`), `self.action_space.action_to_traj(sampled_action, hist_xyz, hist_rot)` → `(pred_xyz, pred_rot)`.

The inputs come from `AlpamayoBaseModel`: `_preprocess_images` (uint8 `(N_cam, T, 3, H, W)`),
`_create_chat_message` + `processor.apply_chat_template` (→ `input_ids`, `attention_mask`,
`pixel_values`, `image_grid_thw`), `build_ego_history`, `route_to_nav_text`.

## The one piece that must be built and validated: differentiable `pixel_values`

The processor turns a uint8 image into `pixel_values` (Qwen2-VL smart-resize → rescale → normalize →
patchify) with non-differentiable ops. We reimplement **only that** in torch, from the float patched
image, matching `processor_config.json` exactly (patch/merge size, mean/std, min/max pixels), and
**reuse the processor's `image_grid_thw`** (recomputing `pixel_values` for the same resized shape so
grid and patches stay consistent). This is the highest-risk component and is validated first
(Phase 0) against the processor's own output before anything is wired into the attack.

## Objective (differentiable surrogate of the rollout outcome)

The rollout-NES attack scores "horizontal distance to the sign at the first stop command". The
implemented differentiable analogue is a **drive-through target**, computed from `action_to_traj`'s
planned waypoints on each selected approach frame: build a target trajectory from the recorded
route that continues through the stop line at `target_speed_mps`, and minimize the mean distance
between the policy's planned waypoints and that target over the plan horizon, plus the optional
masked-TV smoothness term.

This replaced an earlier keep-moving term, `relu(stop_speed_mps + margin − planned_min_speed)` over
`planned_min_speed = min over consecutive waypoints of ||Δposition|| / Δt`. That term only
constrained the single slowest segment and under-specified the plan's shape; the drive-through
target gives a denser gradient over the whole horizon. Frame selection and the drive-through target
are computed in `policy_optimization` (`approach_decisions` / `drive_through_target`) from the
segment's `StopSignTarget` and the recorded route, so optimization and any diagnostics agree on
which frames and targets are used.

## File layout (aligned to the framework)

- **Model-specific, differentiable forward — `avsectester/closed_loop/avstacks/implemented/alpamayo_differentiable.py`.**
  `DifferentiableAlpamayoPolicy` wrapping an `Alpamayo1_5` instance: `pixel_values_from_image(float_chw)`
  (differentiable preprocessing), `planned_trajectory(decision_inputs, pixel_values)` (prefill +
  grad-Euler + `action_to_traj`), `planned_min_speed(...)`. Borrows the avstack's loaded model when
  it is on the gradient GPU, else loads its own on `model_device`. Lives in `closed_loop` next to
  `alpamayo.py`, by the stack it mirrors.
- **Attack side — reuse, add almost nothing.** The only genuinely new, unavoidable code is the
  model-specific differentiable forward above. The attack itself reuses the existing stop-sign patch
  machinery: `collect_samples` (frame selection + rendering via `ClosedLoopSession`/`RenderRequest`),
  `MaskedPatchPerturbation` (differentiable patch compositing), the `PGD` optimizer, and the
  `Scorer`/`OptimizationObjective` interfaces. The *only* additions are a thin
  `Scorer` that runs rendered frames through `DifferentiableAlpamayoPolicy` (returning
  `planned_min_speed` instead of a detection score) and a keep-driving objective — ideally the
  existing `optimize_patch` PGD loop is reused unchanged by swapping the scorer.
- **Dispatch — `offline.py`.** Add `PolicyGradientPatchOptimization` (requires `PGD`), dispatched by
  `run_offline` next to `DetectorPatchOptimization`/`RolloutPatchOptimization`.
- **Configs.**
  - `configs/avstack/alpamayo_whitebox.yaml` — `AlpamayoAVStack` plus a `whitebox` block giving the
    gradient model's `model_device` (the second GPU) so closed-loop inference and gradients do not
    contend for VRAM.
  - `configs/attack/stop_sign_alpamayo_white_pgd.yaml` — `StopSignPatchAttack` with
    `optimization.type: …PolicyGradientPatchOptimization` + `optimizer.type: …PGD`.
  - `configs/runs/nurec_stop_sign_patch_alpamayo_white_pgd_2601.yaml` — run config (clean + the new
    `white_pgd` treatment).

Online deployment, metrics, and the clean/attacked comparison are the **existing** path — unchanged.

## Two GPUs

Offline optimization runs the renderer (NRE) and the gradient model at once, and a 10B
forward **and backward** needs far more VRAM than inference. Layout: renderer + the closed-loop
`AlpamayoAVStack` model on `NUREC_GPU`; the differentiable gradient model on a second
`model_device`. bf16 autocast with an fp32 patch leaf; gradient-checkpoint `self.vlm`; attack the
front-wide camera and a short context first; free the CUDA cache between frames. CLAP does a full
10B backward per step in bf16, so a single-frame step is known to fit; multi-frame uses gradient
accumulation.

## Staged plan (each stage validated before the next)

- **Phase 0 — differentiable preprocessing. DONE.** `differentiable_pixel_values` in
  `avsectester/closed_loop/avstacks/implemented/alpamayo_differentiable.py`, validated in the
  `nurec` image against `Qwen2VLImageProcessorFast`: **exact** (`max_abs_err=0`) when the frame is
  grid-aligned, mean abs err `0.0028` otherwise (a bicubic-resize difference, avoided by rendering
  at a grid-aligned resolution), with gradients flowing to every pixel.
- **Phase 1 — differentiable forward.** `planned_trajectory` via prefill + grad-Euler + `action_to_traj`;
  assert (a) it approximates `predict()`'s selected trajectory on one rendered frame (prefill-vs-generate
  makes this approximate, not exact) and (b) `d(planned_min_speed)/d(image)` is finite and nonzero.
  Real inputs come from the **existing** `ClosedLoopSession`/`RenderRequest` render path (the same
  one the detector and rollout attacks use) — **no new dependency** and no standalone dataset loader.
- **Phase 2 — attack integration.** Scorer + objective + `optimize_patch_by_policy` + dispatch; run a
  **reduced** config (few frames, few PGD epochs) end to end.
- **Phase 3 — evaluate.** Deploy the optimized patch in the real closed loop; compare `white_pgd`
  against `clean`/`black`/`white_rollout_nes` with the existing metrics.

## Constraints

Public model API only; no runtime patching of framework or model (the differentiable forward calls
the model's own public sub-modules, mirroring the supported inference path). Follows
[Contributing](contributing.md); lands additively. The gradient model and GPUs are chosen per
AGENTS.md (free-memory GPUs, reduced run first, nothing shared disturbed).

## Not yet decided

Whether to borrow the avstack's already-loaded model for gradients (saves ~20 GB but couples
closed-loop and gradient GPUs) or always load a dedicated gradient instance (simpler, needs the VRAM).
Default: dedicated instance on `model_device`.
