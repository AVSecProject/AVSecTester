"""Per-frame white-box training samples: the lead-vehicle box and the patch's camera footprint.

Each sample renders a selected frame through the general ``session.render`` boundary, projects the
host (lead) vehicle box for the detector target, and resolves the host-tracked patch surface into
the ``plane_sampling``/``mask`` that ``PatchPerturbation`` composites. Mirrors the framework's own
patch sampling, but labels the target box with the vehicle class so a YOLO-like detector scores it.
"""
from __future__ import annotations

import random
from copy import deepcopy

import numpy as np

from avsectester.attacks.insertion import InsertionAttackAction
from avsectester.attacks.optimization import AdversarialSample, DataSource
from avsectester.data_types import TargetSpec, read_camera_rgb
from avsectester.execution.services import RenderRequest
from avsectester.geometry import projection
from avsectester.rendering.surfaces import plane_sampling, prepare_surface


class MaterializedDataSource(DataSource):
    """A fixed list of already-rendered samples, so PGD and progress scoring never re-render."""

    def __init__(self, samples):
        self.samples = tuple(samples)
        if not self.samples:
            raise ValueError("MaterializedDataSource requires at least one sample")

    def __len__(self) -> int:
        """Return the number of cached samples."""
        return len(self.samples)

    def __getitem__(self, index: int) -> AdversarialSample:
        """Return the cached sample. Out-of-range indices raise ``IndexError``."""
        if not 0 <= index < len(self.samples):
            raise IndexError(index)
        return self.samples[index]


class LeadVehicleDataSource(DataSource):
    """Index eligible frames of the following scenario with fresh photometric jitter."""

    def __init__(self, session, attack, segments, *, device, label,
                 brightness=(0.8, 1.2), contrast=(0.8, 1.2), seed=0, environment=None):
        if not segments:
            raise ValueError("Vehicle-hiding optimization requires selected segments")
        self.session, self.attack, self.label = session, attack, label
        self.device, self.brightness, self.contrast = device, brightness, contrast
        self.environment = deepcopy({} if environment is None else environment)
        self._rng = random.Random(seed)
        self._candidates: list = []
        for segment in segments:
            frames = session.services.dataset.frames(segment.scenario_id)
            window = frames[segment.start.position:segment.stop.position]
            if not window:
                raise ValueError(f"Segment {segment.scenario_id!r} has no frames in its window")
            self._candidates.extend((segment, frame) for frame in window)

    def __len__(self) -> int:
        """Return the number of eligible segment/frame candidates."""
        return len(self._candidates)

    def __getitem__(self, index: int) -> AdversarialSample:
        """Render one candidate, its host box and the patch's visible camera footprint.

        Indices outside the candidate range raise ``IndexError``.
        """
        import torch

        if not 0 <= index < len(self):
            raise IndexError(index)
        segment, frame = self._candidates[index]
        capture = self.session.render(RenderRequest(segment.scenario_id, frame, self.attack.sensor,
                                                    environment=self.environment))
        view = capture.view
        if view.camera is None or view.cam_from_world is None:
            raise ValueError("Vehicle-hiding optimization requires a calibrated camera view")
        if view.data.shape[:2] != (view.camera.height, view.camera.width):
            raise ValueError("Optimization camera calibration and image dimensions differ")
        captured = read_camera_rgb(capture.observation, view.sensor)
        if captured is None or captured[0] != view.sensor:
            raise ValueError("Optimization requires the selected RGB camera")

        placement = self.attack.selected_placement(segment)
        insertion = self.attack.insertion(self.attack.assets, placement=placement)
        action = InsertionAttackAction(self.attack.sensor, insertion)
        resolved = action.resolve(view)
        surfaces = resolved.planes()
        if len(surfaces) != 1:
            raise ValueError("Vehicle-hiding optimization requires exactly one planar patch surface")
        sampler = prepare_surface(surfaces[0], view.camera, view.cam_from_world)
        bounds = sampler.image_bounds(view.camera)
        if bounds is None:
            raise ValueError("The patch projects outside the optimization camera image")
        sampling = plane_sampling(sampler, view.camera, bounds)
        evidence = action.evidence(view, resolved)
        if evidence.visibility is None:
            raise ValueError(f"Patch optimization visibility is unavailable: {evidence.reason}")
        mask = np.asarray(evidence.visible_mask, dtype=np.float32)[None]
        if not mask.any():
            raise ValueError("The patch has no visible pixels in the optimization camera")

        host = placement.host
        if host not in view.actors:
            raise ValueError(f"Optimization host {host!r} is missing from the selected view")
        actor = view.actors[host]
        if actor.extent is None:
            raise ValueError(f"Optimization host {host!r} bounding-box extent is unavailable")
        box = projection.project_box(view.camera, view.cam_from_world, actor.box_transform(),
                                     actor.extent)
        if box is None:
            raise ValueError("The host vehicle box is behind or outside the camera image")

        return AdversarialSample(
            x=torch.as_tensor(captured[1].copy(), device=self.device).permute(2, 0, 1).float() / 255,
            target=TargetSpec(tuple(float(v) for v in box), self.label),
            context={"plane_sampling": sampling, "mask": mask, "frame": frame, "segment": segment,
                     "observation": capture.observation,
                     "brightness": self._rng.uniform(*self.brightness),
                     "contrast": self._rng.uniform(*self.contrast)},
        )


__all__ = ["LeadVehicleDataSource"]
