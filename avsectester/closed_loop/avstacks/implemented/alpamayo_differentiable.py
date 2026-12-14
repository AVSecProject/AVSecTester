"""Differentiable forward through the Alpamayo 1.5 policy for white-box patch attacks.

The deployed policy is non-differentiable in two places: ``AlpamayoBaseModel.predict`` builds
``pixel_values`` with the image processor on uint8 images under ``torch.no_grad()``, and
``Alpamayo1_5.sample_trajectories_from_data_with_vlm_rollout`` uses ``vlm.generate`` (discrete
sampling) and a ``no_grad`` diffusion sampler. This module provides a differentiable *surrogate* of
the same model — a single VLM prefill, a gradient-enabled flow-matching Euler sampler, and the
model's own ``action_space.action_to_traj`` — so a loss on the planned trajectory backpropagates to
the camera pixels. It mirrors the CLAP project's approach on the same checkpoint; here the optimized
variable is an image patch rather than a prompt.

To guarantee the forward sees the *same* inputs as ``predict()``, this wrapper reuses the loaded
``Alpamayo15Model``'s own input construction (``_preprocess_images``, ``_create_chat_message``, the
processor and ``build_ego_history``). The only replacements are (a) a differentiable ``pixel_values``
for the patched camera frame and (b) the grad-enabled inference. Only the model's own public
sub-modules are used. Heavy dependencies load lazily, so importing this module does not require the
NuRec image's Python environment.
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
    """Reproduce the Qwen3-VL ``pixel_values`` rows for one image, differentiably, from float [0, 1].

    ``image01`` is a ``(3, H, W)`` float tensor; ``grid_thw`` is the processor's ``image_grid_thw``
    row ``(grid_t, grid_h, grid_w)`` for that image. Resizing to the grid-aligned resolution
    reproduces the processor's output exactly when the frame is already grid-aligned. Differentiable
    with respect to ``image01``. Validated against ``Qwen2VLImageProcessorFast`` in the NuRec image.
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


def _image_row_bounds(image_grid_thw: Any, image_index: int) -> tuple[int, int]:
    """Start and end rows of image ``image_index`` within the stacked ``pixel_values``."""
    products = (image_grid_thw[:, 0] * image_grid_thw[:, 1] * image_grid_thw[:, 2]).tolist()
    start = int(sum(products[:image_index]))
    return start, start + int(products[image_index])


def euler_with_grad(diffusion: Any, batch_size: int, step_fn: Any, device: Any, *,
                    seed: int, dtype: Any) -> Any:
    """Flow-matching Euler integration with gradients enabled.

    A gradient-enabled copy of the model's ``diffusion.sample`` Euler loop, so a loss on the sampled
    action backpropagates through every denoising step. Deterministic for a fixed ``seed``.
    """
    import torch

    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    x = torch.randn(batch_size, *diffusion.x_dims, device=device, dtype=dtype)
    steps = diffusion.num_inference_steps
    times = torch.linspace(0.0, 1.0, steps + 1, device=device)
    n_dim = len(diffusion.x_dims)
    shape = (batch_size, *([1] * n_dim))
    for index in range(steps):
        dt = (times[index + 1] - times[index]).expand(shape).to(dtype)
        t_start = times[index].expand(shape).to(dtype)
        with torch.autocast("cuda", dtype=dtype):
            v = step_fn(x=x, t=t_start)
        x = x + dt * v
    return x


class DifferentiableAlpamayoPolicy:
    """A gradient path from one decision's camera frames to the planned trajectory.

    Wraps a loaded ``alpasim_driver`` ``Alpamayo15Model`` (the object ``AlpamayoAVStack._model``
    already holds) and reuses its input construction so the forward is faithful to ``predict()``.
    ``model_device`` optionally runs the gradient forward on a second GPU; by default it reuses the
    wrapper's own device and loaded weights.
    """

    def __init__(self, driver_model: Any, *, model_device: str | None = None, seed: int = 0) -> None:
        import torch

        self.driver = driver_model
        self.hf = driver_model._model          # transformers Alpamayo1_5
        self.processor = driver_model._processor
        self.helper = driver_model._helper
        self.camera_ids = driver_model._camera_ids
        self.context_length = driver_model._context_length
        self.dtype = getattr(driver_model, "DTYPE", torch.bfloat16)
        self.seed = seed
        self.device = torch.device(model_device) if model_device else driver_model._device
        if model_device and str(self.device) != str(driver_model._device):
            self.hf = self.hf.to(self.device)  # dedicated gradient copy on the second GPU
        for parameter in self.hf.parameters():
            parameter.requires_grad_(False)

    # ---- input construction, reusing the driver's own methods (fidelity with predict()) ----
    def build_inputs(self, camera_images: Mapping[str, Any], ego_pose_history: Sequence[Any],
                     route: Any) -> dict[str, Any]:
        """Build tokenized inputs + ego history exactly as ``AlpamayoBaseModel.predict`` does."""
        from alpasim_driver.models.alpamayo_base import build_ego_history, route_in_rig_at_t0
        from alpasim_driver.models.nav_text import route_to_nav_text

        latest = max(max(ts for ts, _ in frames) for frames in camera_images.values())
        ego_xyz, ego_rot, pose_t0 = build_ego_history(
            list(ego_pose_history), latest, self.driver.NUM_HISTORY_STEPS, self.driver.HISTORY_TIME_STEP)
        nav_text = (route_to_nav_text(route_in_rig_at_t0(route, list(ego_pose_history), pose_t0))
                    if route is not None else None)
        image_frames = self.driver._preprocess_images(camera_images)   # (N_cam, T, 3, H, W) uint8
        messages = self.driver._create_chat_message(image_frames, nav_text)
        tokenized = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False, continue_final_message=True,
            return_dict=True, return_tensors="pt")
        return {"tokenized": self.helper.to_device(dict(tokenized), self.device),
                "ego_history_xyz": ego_xyz.to(self.device), "ego_history_rot": ego_rot.to(self.device),
                "image_frames": image_frames, "camera_count": len(self.camera_ids)}

    def image_index_of(self, camera: str, frame_position: int) -> int:
        """Flattened image index of ``camera``'s ``frame_position``-th frame in the chat-message order.

        Images are ordered camera-by-camera (sorted by ``CAMERA_NAME_TO_INDEX``), each camera's
        ``context_length`` frames oldest-first, matching ``_preprocess_images``.
        """
        from alpasim_driver.models.alpamayo_base import CAMERA_NAME_TO_INDEX

        order = sorted(self.camera_ids, key=lambda cam: CAMERA_NAME_TO_INDEX[cam])
        return order.index(camera) * self.context_length + frame_position

    def patched_image_index(self, sensor_id: str) -> int:
        """Flattened image index of ``sensor_id``'s most recent frame in the chat-message order."""
        return self.image_index_of(sensor_id, self.context_length - 1)

    def splice_pixel_values(self, inputs: Mapping[str, Any], patches: Sequence[tuple[Any, int]]) -> Any:
        """Full ``pixel_values`` with the rows of every ``(frame01, image_index)`` made differentiable.

        A physical patch is on the sign in *every* view that sees it, so every such image's rows are
        replaced with a differentiable ``pixel_values`` block from its composited camera frame; all
        other rows keep the processor's (constant) output. This is what gives the gradient leverage.
        """
        import torch

        grid = inputs["tokenized"]["image_grid_thw"]
        base = inputs["tokenized"]["pixel_values"].to(self.device, self.dtype)
        replacements = {int(index): differentiable_pixel_values(
            frame01.to(self.device), grid[index].tolist()).to(self.dtype) for frame01, index in patches}
        pieces = []
        for image_index in range(int(grid.shape[0])):
            start, end = _image_row_bounds(grid, image_index)
            pieces.append(replacements[image_index] if image_index in replacements else base[start:end])
        return torch.cat(pieces, dim=0)

    # ---- differentiable inference (prefill -> grad Euler -> action_to_traj) ----
    def planned_trajectory(self, inputs: Mapping[str, Any], pixel_values: Any) -> tuple[Any, Any]:
        """Differentiable planned ``(positions, rotations)`` for the single sampled trajectory."""
        import torch

        model = self.hf
        tok = inputs["tokenized"]
        input_ids = tok["input_ids"].to(self.device)
        attention_mask = tok.get("attention_mask")
        attention_mask = None if attention_mask is None else attention_mask.to(self.device)
        image_grid_thw = tok["image_grid_thw"].to(self.device)
        ego_xyz, ego_rot = inputs["ego_history_xyz"], inputs["ego_history_rot"]

        input_ids = model.fuse_traj_tokens(
            input_ids, {"ego_history_xyz": ego_xyz, "ego_history_rot": ego_rot})
        with torch.autocast("cuda", dtype=self.dtype):
            vlm_outputs = model.vlm(
                input_ids=input_ids, attention_mask=attention_mask,
                pixel_values=pixel_values.to(self.dtype), image_grid_thw=image_grid_thw,
                use_cache=True, output_hidden_states=False)
        prompt_cache = vlm_outputs.past_key_values
        prefill_len = prompt_cache.get_seq_length()
        rope_deltas = model.vlm.model.rope_deltas
        n_tokens = model.action_space.get_action_space_dims()[0]
        offset = torch.full((1,), prefill_len, device=self.device, dtype=torch.long)
        position_ids, expert_mask = model._build_expert_pos_ids_and_attn_mask(
            offset=offset, rope_deltas=rope_deltas, kv_cache_seq_len=prefill_len,
            n_diffusion_tokens=n_tokens, b_star=1, device=self.device, prefix_mask=attention_mask)
        extra = {"is_causal": False} if model.config.expert_non_causal_attention else {}

        def step_fn(x: Any, t: Any) -> Any:
            embeds = model.action_in_proj(x, t)
            if embeds.dim() == 2:
                embeds = embeds.view(x.shape[0], n_tokens, -1)
            out = model.expert(inputs_embeds=embeds, position_ids=position_ids,
                               past_key_values=prompt_cache, attention_mask=expert_mask,
                               use_cache=True, **extra)
            prompt_cache.crop(prefill_len)
            hidden = out.last_hidden_state[:, -n_tokens:]
            return model.action_out_proj(hidden).view(-1, *model.action_space.get_action_space_dims())

        sampled = euler_with_grad(model.diffusion, 1, step_fn, self.device, seed=self.seed, dtype=self.dtype)
        return model.action_space.action_to_traj(sampled, ego_xyz[:, -1], ego_rot[:, -1])


def planned_speed_profile(positions: Any, output_frequency_hz: float = 10.0) -> Any:
    """Differentiable per-waypoint horizontal speed (m/s) along the planned trajectory.

    ``positions`` is ``(..., T, 3)`` in metres at ``output_frequency_hz``; returns the ``(T - 1,)``
    horizontal speed between consecutive waypoints. This is the speed profile whose minimum
    ``rollout_optimization._issues_stop_command`` compares against the stop threshold — exposing the
    whole profile (not just its minimum) lets the objective penalise every waypoint that dips below
    the threshold, which is far better conditioned than a single ``min`` dominated by the eventual stop.
    """
    import torch

    positions = positions.reshape(-1, positions.shape[-1])
    steps = torch.linalg.norm(positions[1:, :2] - positions[:-1, :2], dim=1)
    return steps * float(output_frequency_hz)


def planned_min_speed(positions: Any, output_frequency_hz: float = 10.0) -> Any:
    """Differentiable minimum horizontal speed between consecutive planned waypoints (m/s).

    The smooth analogue of ``rollout_optimization.planned_min_speed``: a low value means the planner
    intends to stop. Equal to ``planned_speed_profile(...).min()``.
    """
    return planned_speed_profile(positions, output_frequency_hz).min()


__all__ = [
    "differentiable_pixel_values",
    "euler_with_grad",
    "DifferentiableAlpamayoPolicy",
    "planned_speed_profile",
    "planned_min_speed",
]
