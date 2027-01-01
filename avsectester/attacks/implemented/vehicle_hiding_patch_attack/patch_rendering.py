"""Differentiable prediction of the deployed patch in a camera image.

The attack's own online phase deploys a black and a white patch, and the renderer captures both.
Every pixel of a textured patch then lies between the two captures, weighted by the texture value
that the pixel sees. The captures carry occlusion, blending, lighting and camera
processing, so one model covers composited patches and native CARLA panels. The simulated camera
of a native panel also mixes the color channels, which one capture of a color chart measures.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import itertools
from typing import Any

import numpy as np
import torch

from avsectester.attacks.insertion.assets import resolve_insertion
from avsectester.attacks.optimization import AdversarialSample, Perturbation
from avsectester.attacks.runtime import OnlineContext
from avsectester.data_types import read_camera_rgb
from avsectester.execution.services import RenderRequest, ensure_fresh
from avsectester.geometry.projection import project_box
from avsectester.rendering.surfaces import plane_sampling, prepare_surface, sample_texture

# Smallest black-to-white change of a pixel that shows the patch rather than image noise.
_VISIBLE_RESPONSE = 8
# Fewest single-color pixels of the chart that determine the color response.
_MIN_CHART_PIXELS = 200


def _color_terms(rgb: torch.Tensor) -> torch.Tensor:
    """Return the linear and quadratic terms of ``(3, ...)`` colors as ``(9, ...)``."""
    r, g, b = rgb
    return torch.stack((r, g, b, r * r, g * g, b * b, r * g, r * b, g * b))


@dataclass(frozen=True)
class PatchView:
    """One camera image with the patch area expressed as a function of its texture.

    ``black`` is the whole image with a black patch. ``white`` is the patch area, given by the
    sampling bounds, with a white patch. Both are 8-bit CHW renders, which keeps many views small.
    ``color_response`` is a ``(3, 9)`` matrix from color terms to the position of each image
    channel between ``black`` and ``white``. ``None`` leaves the channels independent.
    """

    black: torch.Tensor
    white: torch.Tensor
    sampling: Any
    host_box: tuple[float, float, float, float]
    visible_pixels: int
    color_response: torch.Tensor | None = None

    def composite(self, texture: torch.Tensor) -> torch.Tensor:
        """Return the CHW image in [0, 1] that shows a CHW ``texture``, differentiable in it."""
        layer = torch.cat((texture, torch.ones_like(texture[:1])))
        seen = sample_texture(layer, self.sampling)
        # Edge pixels see the texture through partial coverage, which the captures include.
        value = seen[:3] / seen[3:].clamp(min=1e-3)
        if self.color_response is not None:
            value = torch.einsum("ct,thw->chw", self.color_response.to(value), _color_terms(value))
        x0, y0, x1, y1 = self.sampling.bounds
        black = unit_image(self.black.to(texture.device))
        low, high = black[:, y0:y1, x0:x1], unit_image(self.white.to(texture.device))
        region = torch.where(seen[3:] > 0, low + (high - low) * value, low).clamp(0, 1)
        rows = torch.cat((black[:, y0:y1, :x0], region, black[:, y0:y1, x1:]), dim=2)
        return torch.cat((black[:, :y0], rows, black[:, y1:]), dim=1)


def unit_image(image: torch.Tensor) -> torch.Tensor:
    """Convert an 8-bit image to floats in [0, 1]."""
    return image.float() / 255


def _captures(session, attack, segment, frame, cameras, textures, environment) -> dict[str, list]:
    """Render each texture through the attack's online phase, one result list per camera.

    Image-space patches leave the world unchanged, so all their images share one world.
    """
    runtimes = []
    online = OnlineContext(0, "setup", frame.timestamp, frame.position)
    try:
        requests = []
        for texture in textures:
            runtime = ensure_fresh(attack.create_runtime(
                segment, texture, session.services.dataset.scenario_map(segment.scenario_id)))
            runtimes.append(runtime)
            world = tuple(runtime.setup(online))
            sensor = tuple(runtime.step(replace(online, stage="step")))
            requests += [RenderRequest(
                segment.scenario_id, frame, camera, environment=environment,
                actions=world + tuple(action for action in sensor if action.sensor == camera))
                for camera in cameras]
        results = ([session.render(request) for request in requests]
                   if attack.deployment == "world" else session.render_batch(requests))
    finally:
        for runtime in runtimes:
            runtime.stop(replace(online, stage="stop"))
    return {camera: list(results[index::len(cameras)]) for index, camera in enumerate(cameras)}


def _pixels(result, camera) -> np.ndarray:
    captured = read_camera_rgb(result.observation, camera)
    if captured is None or captured[0] != camera:
        raise ValueError(f"Rendered observation has no RGB image of camera {camera!r}")
    return captured[1]


def view_patches(session, attack, segment, frame, cameras, environment) -> dict[str, PatchView | None]:
    """Capture both probe textures per camera. A camera without host and patch maps to None."""
    black = np.zeros((8, 8, 4), np.uint8)
    black[..., 3] = 255
    captures = _captures(session, attack, segment, frame, cameras,
                         (black, np.full_like(black, 255)), environment)
    return {camera: _patch_view(attack, segment, frame, camera, captures[camera])
            for camera in cameras}


def _patch_view(attack, segment, frame, camera, captures) -> PatchView | None:
    view = captures[0].view
    if view.camera is None or view.cam_from_world is None:
        raise ValueError(f"Patch optimization requires a calibrated camera {camera!r}")
    insertion = attack.insertion(attack.assets, segment)
    host = view.actors.get(insertion.placement.host)
    if host is None or host.extent is None:
        raise ValueError(f"Patch host {insertion.placement.host!r} is missing at {frame}")
    box = project_box(view.camera, view.cam_from_world, host.box_transform(), host.extent)
    (surface,) = resolve_insertion(insertion, view.actors, view.ego).planes()
    sampler = prepare_surface(surface, view.camera, view.cam_from_world)
    bounds = sampler.image_bounds(view.camera)
    if box is None or bounds is None:
        return None
    low, high = (_pixels(capture, camera) for capture in captures)
    x0, y0, x1, y1 = bounds
    response = high[y0:y1, x0:x1].astype(np.int16) - low[y0:y1, x0:x1]
    visible = int((response > _VISIBLE_RESPONSE).all(axis=-1).sum())
    to_tensor = lambda image: torch.as_tensor(image.copy()).permute(2, 0, 1)
    return PatchView(to_tensor(low), to_tensor(high[y0:y1, x0:x1]),
                     plane_sampling(sampler, view.camera, bounds),
                     tuple(float(value) for value in box), visible)


def _color_chart() -> np.ndarray:
    """Return a 6x6 chart with every combination of three levels per channel."""
    colors = list(itertools.product((0, 128, 255), repeat=3))
    colors += colors[1::3]
    order = np.random.default_rng(0).permutation(len(colors))
    cells = np.array(colors, np.uint8)[order].reshape(6, 6, 3).repeat(16, 0).repeat(16, 1)
    return np.dstack((cells, np.full(cells.shape[:2], 255, np.uint8)))


def measure_color_response(session, attack, segment, frame, camera, environment,
                           view: PatchView) -> torch.Tensor:
    """Fit the color response of a native panel from one capture of a color chart."""
    chart = _color_chart()
    capture, = _captures(session, attack, segment, frame, (camera,), (chart,), environment)[camera]
    image = _pixels(capture, camera)
    x0, y0, x1, y1 = view.sampling.bounds
    texture = torch.as_tensor(chart).permute(2, 0, 1).float() / 255
    seen = sample_texture(texture, view.sampling)
    squares = sample_texture(torch.cat((texture[:3] ** 2, texture[3:])), view.sampling)
    low, high = unit_image(view.black[:, y0:y1, x0:x1]), unit_image(view.white)
    span = high - low
    # Pixels across an edge of the chart mix colors and do not show the response to one color.
    pure = ((squares[:3] - seen[:3] ** 2).amax(0) < 1e-4) & (seen[3] > .999) & (span.amin(0) > .2)
    if int(pure.sum()) < _MIN_CHART_PIXELS:
        raise ValueError(f"The panel is too small in {camera!r} to measure its color response")
    captured = torch.as_tensor(image[y0:y1, x0:x1].copy()).permute(2, 0, 1).float() / 255
    position = ((captured - low) / span.clamp(min=1e-3))[:, pure]
    return torch.linalg.lstsq(_color_terms(seen[:3, pure]).T, position.T).solution.T


def spread_frames(session, segment, count: int) -> tuple:
    """Return up to ``count`` evenly spaced frames of a segment at which a deployment can start."""
    frames = session.services.dataset.frames(segment.scenario_id)
    window = [frame for frame in frames[segment.start.position:segment.stop.position]
              if session.can_start_at(frame.position)]
    if not window:
        raise ValueError(f"Segment {segment.scenario_id!r} has no frame that can deploy the patch")
    positions = np.unique(np.linspace(0, len(window) - 1, min(count, len(window))).round())
    return tuple(window[int(position)] for position in positions)


class TexturePerturbation(Perturbation):
    """An opaque CHW texture in [0, 1] that starts at gray."""

    def __init__(self, size: tuple[int, int], device: str, seed: int) -> None:
        self.size, self.device, self.seed = size, device, seed

    def init(self) -> torch.Tensor:
        noise = torch.rand((3, *self.size), generator=torch.Generator().manual_seed(self.seed))
        return (.45 + .1 * noise).to(self.device).requires_grad_(True)

    def apply(self, sample: AdversarialSample, delta: torch.Tensor) -> torch.Tensor:
        return self.project(delta)

    def project(self, delta: torch.Tensor) -> torch.Tensor:
        return delta.clamp(0, 1)

    def export(self, delta: torch.Tensor) -> np.ndarray:
        rgb = (self.project(delta.detach()).permute(1, 2, 0).cpu().numpy() * 255).round()
        return np.dstack((rgb, np.full(self.size, 255))).astype(np.uint8)
