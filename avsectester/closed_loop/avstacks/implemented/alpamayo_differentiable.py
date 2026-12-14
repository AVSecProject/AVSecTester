"""Differentiable forward through the Alpamayo 1.5 policy for white-box attacks.

The deployed policy is non-differentiable in two places: ``AlpamayoBaseModel.predict`` builds
``pixel_values`` with the image processor on uint8 images under ``torch.no_grad()``, and
``Alpamayo1_5.sample_trajectories_from_data_with_vlm_rollout`` uses ``vlm.generate`` (discrete
sampling) and a ``no_grad`` diffusion sampler. This module provides a differentiable *surrogate* of
the same model — a single VLM prefill, a gradient-enabled flow-matching Euler sampler, and the
model's own ``action_space.action_to_traj`` — so a loss on the planned trajectory backpropagates to
the camera pixels. It mirrors the approach of the CLAP project (soft-prompt optimization on the same
checkpoint); here the optimized variable is an image patch rather than a prompt.

Only the model's own public sub-modules are used (``vlm``, ``expert``, ``diffusion``,
``action_space``, ``action_in_proj``/``action_out_proj``, ``fuse_traj_tokens``,
``_build_expert_pos_ids_and_attn_mask``). Heavy dependencies (``torch``, ``alpamayo1_5``) load
lazily, so importing this module does not require the NuRec image's Python environment.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

# Qwen3-VL image-processor constants (verified against Qwen2VLImageProcessorFast in the NuRec image:
# patch 16, merge 2, temporal 2, mean/std 0.5, rescale 1/255, bicubic resize).
_PATCH = 16
_MERGE = 2
_TEMPORAL = 2
_IMAGE_MEAN = 0.5
_IMAGE_STD = 0.5


def differentiable_pixel_values(image01: Any, grid_thw: Sequence[int]) -> Any:
    """Reproduce the Qwen3-VL ``pixel_values`` differentiably from a float image in [0, 1].

    ``image01`` is a ``(3, H, W)`` float tensor; ``grid_thw`` is the processor's
    ``image_grid_thw`` row ``(grid_t, grid_h, grid_w)`` for the same frame. Resizing to the
    grid-aligned resolution (``grid_h*patch`` by ``grid_w*patch``) reproduces the processor's output
    exactly when the frame is already grid-aligned; otherwise a bicubic resize matches it closely.
    The result is differentiable with respect to ``image01``.
    """
    import torch
    import torch.nn.functional as F

    grid_t, grid_h, grid_w = (int(v) for v in grid_thw)
    resized_h, resized_w = grid_h * _PATCH, grid_w * _PATCH
    x = F.interpolate(image01[None], size=(resized_h, resized_w), mode="bicubic",
                      align_corners=False, antialias=True)[0].clamp(0, 1)
    mean = torch.as_tensor(_IMAGE_MEAN, dtype=x.dtype, device=x.device)
    std = torch.as_tensor(_IMAGE_STD, dtype=x.dtype, device=x.device)
    x = (x - mean) / std
    channels = x.shape[0]
    x = x[None].repeat(_TEMPORAL, 1, 1, 1)  # (temporal, C, H, W)
    x = x.reshape(grid_t, _TEMPORAL, channels, grid_h // _MERGE, _MERGE, _PATCH,
                  grid_w // _MERGE, _MERGE, _PATCH)
    x = x.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return x.reshape(grid_t * grid_h * grid_w, channels * _TEMPORAL * _PATCH * _PATCH)


def euler_with_grad(diffusion: Any, batch_size: int, step_fn: Any, device: Any, *,
                    seed: int, dtype: Any) -> Any:
    """Flow-matching Euler integration with gradients enabled.

    A gradient-enabled copy of the model's ``diffusion.sample`` Euler loop, so a loss on the sampled
    action backpropagates through every denoising step to the expert's inputs (and thus the KV
    cache and the image). Deterministic for a fixed ``seed``.
    """
    import torch

    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    x = torch.randn(batch_size, *diffusion.x_dims, device=device, dtype=dtype)
    steps = diffusion.num_inference_steps
    times = torch.linspace(0.0, 1.0, steps + 1, device=device)
    n_dim = len(diffusion.x_dims)
    for index in range(steps):
        dt = (times[index + 1] - times[index]).view(1, *([1] * n_dim)).expand(batch_size, *([1] * n_dim)).to(dtype)
        t_start = times[index].view(1, *([1] * n_dim)).expand(batch_size, *([1] * n_dim)).to(dtype)
        with torch.autocast("cuda", dtype=dtype):
            v = step_fn(x=x, t=t_start)
        x = x + dt * v
    return x


class DifferentiableAlpamayoPolicy:
    """A gradient path from one decision's camera frames to the planned trajectory.

    Wraps a loaded ``Alpamayo1_5`` model, its processor and the ``alpamayo1_5.helper`` module — the
    objects the ``AlpamayoAVStack``/``Alpamayo15Model`` wrapper already builds. The same wrapper is
    reused for closed-loop inference; this adds only the differentiable surrogate for optimization.
    """

    def __init__(self, model: Any, processor: Any, helper: Any, *, device: str,
                 camera_indices: Any, context_length: int, dtype: Any = None) -> None:
        import torch

        self.model = model
        self.processor = processor
        self.helper = helper
        self.device = device
        self.camera_indices = camera_indices
        self.context_length = context_length
        self.dtype = dtype if dtype is not None else torch.bfloat16
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    def tokenize(self, frames_uint8: Any, nav_text: str | None) -> Mapping[str, Any]:
        """Run the processor once on uint8 frames to get ``input_ids``/``image_grid_thw`` layout.

        ``frames_uint8`` is ``(N_cameras, context_length, 3, H, W)`` uint8, matching
        ``AlpamayoBaseModel._preprocess_images``. The returned ``pixel_values`` are replaced by the
        differentiable version in :meth:`planned_trajectory`; everything else (tokens, grid) is
        reused unchanged.
        """
        messages = self.helper.create_message(
            frames_uint8.flatten(0, 1), self.camera_indices,
            num_frames_per_camera=self.context_length, nav_text=nav_text,
        )
        return self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False,
            continue_final_message=True, return_dict=True, return_tensors="pt",
        )

    def planned_trajectory(self, tokenized: Mapping[str, Any], pixel_values: Any,
                           ego_history_xyz: Any, ego_history_rot: Any, *, seed: int) -> tuple[Any, Any]:
        """Differentiable prefill → gradient Euler sampling → trajectory.

        ``pixel_values`` is the differentiable tensor from :func:`differentiable_pixel_values`,
        replacing the processor's fixed value. Returns ``(positions, rotations)`` for the single
        sampled trajectory, differentiable with respect to ``pixel_values``.
        """
        import torch

        model = self.model
        tokenized = dict(tokenized)
        input_ids = tokenized.pop("input_ids").to(self.device)
        attention_mask = tokenized.get("attention_mask")
        attention_mask = None if attention_mask is None else attention_mask.to(self.device)
        image_grid_thw = tokenized["image_grid_thw"].to(self.device)
        pixel_values = pixel_values.to(self.device, self.dtype)

        input_ids = model.fuse_traj_tokens(
            input_ids, {"ego_history_xyz": ego_history_xyz, "ego_history_rot": ego_history_rot})

        # Pass input_ids directly (no suffix to inject, unlike CLAP): the VLM locates image-token
        # positions from input_ids and scatters vision features computed from pixel_values, so
        # gradients still flow image -> vision encoder -> KV cache.
        vlm_outputs = model.vlm(
            input_ids=input_ids, attention_mask=attention_mask,
            pixel_values=pixel_values, image_grid_thw=image_grid_thw,
            use_cache=True, output_hidden_states=False,
        )
        prompt_cache = vlm_outputs.past_key_values
        prefill_seq_len = prompt_cache.get_seq_length()
        rope_deltas = model.vlm.model.rope_deltas
        n_diffusion_tokens = model.action_space.get_action_space_dims()[0]
        offset = torch.full((1,), prefill_seq_len, device=self.device, dtype=torch.long)
        position_ids, expert_attn_mask = model._build_expert_pos_ids_and_attn_mask(
            offset=offset, rope_deltas=rope_deltas, kv_cache_seq_len=prefill_seq_len,
            n_diffusion_tokens=n_diffusion_tokens, b_star=1, device=self.device,
            prefix_mask=attention_mask,
        )
        forward_kwargs = {"is_causal": False} if model.config.expert_non_causal_attention else {}

        def step_fn(x: Any, t: Any) -> Any:
            future_token_embeds = model.action_in_proj(x, t)
            if future_token_embeds.dim() == 2:
                future_token_embeds = future_token_embeds.view(x.shape[0], n_diffusion_tokens, -1)
            expert_out = model.expert(
                inputs_embeds=future_token_embeds, position_ids=position_ids,
                past_key_values=prompt_cache, attention_mask=expert_attn_mask,
                use_cache=True, **forward_kwargs,
            )
            prompt_cache.crop(prefill_seq_len)
            last_hidden = expert_out.last_hidden_state[:, -n_diffusion_tokens:]
            return model.action_out_proj(last_hidden).view(-1, *model.action_space.get_action_space_dims())

        sampled_action = euler_with_grad(model.diffusion, 1, step_fn, self.device,
                                         seed=seed, dtype=self.dtype)
        positions, rotations = model.action_space.action_to_traj(
            sampled_action, ego_history_xyz[:, -1], ego_history_rot[:, -1])
        return positions, rotations


def planned_min_speed(positions: Any, timestamps_us: Any) -> Any:
    """Differentiable minimum horizontal speed between consecutive planned waypoints (m/s).

    ``positions`` is ``(T, 3)`` (or ``(1, T, 3)``) in metres; ``timestamps_us`` is ``(T,)`` in
    microseconds. The smooth analogue of ``rollout_optimization.planned_min_speed``: a low value
    means the planner intends to stop.
    """
    import torch

    positions = positions.reshape(-1, positions.shape[-1])
    horizontal = positions[:, :2]
    steps = torch.linalg.norm(horizontal[1:] - horizontal[:-1], dim=1)
    dt = (timestamps_us[1:] - timestamps_us[:-1]).to(steps.dtype) / 1e6
    return (steps / dt).min()


__all__ = [
    "differentiable_pixel_values",
    "euler_with_grad",
    "DifferentiableAlpamayoPolicy",
    "planned_min_speed",
]
