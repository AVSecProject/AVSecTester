"""Closed-loop LiDAR spoofing that ray casts the phantom and lets it cast a shadow.

The supplied :class:`~avsectester.implemented_attacks.lidar_spoofing_attack.attack.LidarSpoofingAttack`
samples the fake vehicle's surface and **appends** the points. That is the ``legacy_additive``
method the offline figures in ``results/presentation`` measure: the sample returns the same
number of points at every range, puts them at elevations no laser occupies, includes the body's
far side, and leaves the background whole so the phantom casts no shadow.

This module keeps every one of that attack's other decisions -- the same mesh, the same pose
options, the same NDSS 2024 physical-constraint model, the same per-case seeding -- and changes
only how the points are produced:

1. fire the sensor's own ``(channel, azimuth_bin)`` grid at the placed mesh and keep the first
   hit of each ray (:func:`~avsec_user_attacks.phantom.scan_phantom`), so returns lie exactly on
   beams, self-occlude, and thin out with range;
2. resolve every firing cell to its single nearest return
   (:func:`~avsec_user_attacks.range_image.single_return_merge`), so a phantom return that
   arrives before the genuine one *replaces* it -- the shadow.

Both steps are the sensor's behaviour, not an extra attacker capability: nothing here assumes
the adversary can delete points, only that the spoofed pulse is earlier, which is the same
assumption that lets it be recorded at all.

Everything is wired through the documented extension points. The attack subclasses the supplied
one and overrides ``create_runtime``; the action is an ordinary
:class:`~avsectester.attack.runtime.SensorAttackAction`. No framework file is patched.

Use it from a configuration with a dotted path::

    attacks:
      raycast_spoofing:
        type: avsec_user_attacks.raycast_spoofing:RaycastLidarSpoofingAttack
        options:
          decision_steps: 20
          distance_m: 5.0
          yaw_deg: 180.0
          channels: 32
          upper_fov_deg: 2.4
          lower_fov_deg: -17.6
          points_per_second: 1120000
          rotation_frequency: 20.0

The beam-grid options must match the LiDAR the scenario actually spawns -- the grid has to be
the sensor's own grid for the merge to mean anything. For ``CarlaLidar`` they are its blueprint
attributes; its defaults are 32 channels, ``+2.4..-17.6`` degrees and 1 120 000 points/s.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from avsectester.attack.runtime import SensorAttackAction
from avsectester.implemented_attacks.lidar_spoofing_attack.action import (
    LidarSpoofSensorAction,
)
from avsectester.implemented_attacks.lidar_spoofing_attack.attack import LidarSpoofingAttack
from avsectester.validation import require_nonnegative_integer
from avsectester.implemented_attacks.lidar_spoofing_attack.physical_model import (
    LidarInjectionModel,
)
from avsectester.attack.runtime import AttackRuntime
from avsectester.attack.segments import split_segments

from .beam_model import BeamGrid
from .meshes import DEFAULT_CAR_PLY, load_vehicle_mesh, place_object
from .phantom import scan_phantom
from .range_image import single_return_merge

if TYPE_CHECKING:
    from avsectester.closed_loop.simulators.base import SensorView

# One native CARLA LiDAR point is four float32 values: x, y, z, intensity.
_LIDAR_FIELDS = 4


def _to_right_handed(xyz: np.ndarray) -> np.ndarray:
    """CARLA's native left-handed cloud (y right) -> the framework's frame (y left)."""
    out = np.array(xyz, dtype=np.float64, copy=True)
    out[:, 1] = -out[:, 1]
    return out


@dataclass
class RaycastSpoofSensorAction(SensorAttackAction):
    """Replace a native CARLA LiDAR capture with one holding the ray-cast phantom and its shadow.

    ``phantom_xyz`` are the scan's returns in the right-handed sensor frame, ``phantom_cell``
    the firing cell each came from, and ``phantom_intensity`` the per-return intensity. ``model``
    is this case's physical-constraint model; it displaces each return **along its own ray**, so
    azimuth and elevation -- and therefore the firing cell -- are preserved exactly and the
    merge stays well defined.
    """

    sensor: str
    beam: BeamGrid
    model: LidarInjectionModel
    phantom_xyz: np.ndarray
    phantom_cell: np.ndarray
    phantom_intensity: np.ndarray
    active_for_us: int | None = 0
    _last_receipt: dict[str, Any] = field(default_factory=dict, init=False, repr=False,
                                          compare=False)

    def receipt_details(self) -> dict[str, Any]:
        """Data-only evidence from the most recent :meth:`apply`."""
        return dict(self._last_receipt)

    def _constrained_phantom(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(moved_xyz, cell, intensity)`` after the azimuth window and the range errors.

        ``spoofable_mask`` is deterministic, so recomputing it here selects exactly the returns
        ``model.apply`` keeps and the cell and intensity arrays stay aligned with them.
        """
        candidates = np.asarray(self.phantom_xyz, dtype=float)
        if not len(candidates):
            return candidates, np.zeros(0, dtype=np.int64), np.zeros(0)
        keep = self.model.spoofable_mask(candidates) & (np.linalg.norm(candidates, axis=1) > 0.0)
        moved = self.model.apply(candidates)
        cell = np.asarray(self.phantom_cell, dtype=np.int64)[keep]
        intensity = np.asarray(self.phantom_intensity, dtype=float)[keep]
        if not (len(moved) == len(cell) == len(intensity)):
            raise RuntimeError(
                f"spoofable_mask kept {len(cell)} returns but apply returned {len(moved)}; "
                "cell and intensity alignment would be wrong")
        return moved, cell, intensity

    def apply(self, data: Any, view: SensorView) -> Any:
        """Return a new capture: the background minus the shadow, plus the phantom's returns."""
        raw = getattr(data, "raw_bytes", None)
        if raw is None:
            raise TypeError(
                "RaycastSpoofSensorAction expects a native LiDAR capture with raw_bytes "
                f"(a SensorCapture), got {type(data).__name__}")
        background = np.frombuffer(raw, dtype=np.float32)
        if background.size % _LIDAR_FIELDS != 0:
            raise ValueError(
                f"LiDAR buffer of {background.size} float32 values is not a whole number of "
                f"{_LIDAR_FIELDS}-field points")
        background = background.reshape(-1, _LIDAR_FIELDS)

        # The native buffer carries no channel or azimuth field, so the firing cell is recovered
        # from the geometry. CARLA's ray_cast puts every return exactly on a beam elevation, so
        # nearest_channel_of is a lookup rather than an approximation.
        bg_xyz = _to_right_handed(background[:, :3])
        bg_distance = np.linalg.norm(bg_xyz, axis=1)
        safe = np.maximum(bg_distance, 1e-9)
        bg_elevation = np.arcsin(np.clip(bg_xyz[:, 2] / safe, -1.0, 1.0))
        bg_azimuth = np.arctan2(bg_xyz[:, 1], bg_xyz[:, 0])
        bg_cell = self.beam.cell_of(self.beam.nearest_channel_of(bg_elevation),
                                    self.beam.azimuth_bin_of(bg_azimuth))

        moved_xyz, cell, intensity = self._constrained_phantom()
        keep_background, keep_phantom, report = single_return_merge(
            self.beam, background_cell=bg_cell, background_distance=bg_distance,
            phantom_cell=cell, phantom_distance=np.linalg.norm(moved_xyz, axis=1))

        kept_xyz, kept_intensity = moved_xyz[keep_phantom], intensity[keep_phantom]
        injected = np.empty((len(kept_xyz), _LIDAR_FIELDS), dtype=np.float32)
        injected[:, 0] = kept_xyz[:, 0]
        injected[:, 1] = -kept_xyz[:, 1]   # right-handed (y left) -> CARLA native (y right)
        injected[:, 2] = kept_xyz[:, 2]
        injected[:, 3] = kept_intensity

        merged = np.vstack([background[keep_background], injected]).astype(np.float32, copy=False)
        self._last_receipt = {
            "sensor": self.sensor,
            "method": "raycast",
            "background_points": int(len(background)),
            "candidate_points": int(len(self.phantom_xyz)),
            "injected_points": int(len(injected)),
            "background_replaced": int(report.background_replaced),
            "phantom_occluded": int(report.phantom_occluded),
            "inserted_into_empty": int(report.inserted_into_empty),
            "dropped_points": int(len(self.phantom_xyz) - len(injected)),
            "total_points": int(len(merged)),
            # Zero on a well-formed single-return cloud; a nonzero value means the recovered
            # grid does not match the sensor's own, which would make the shadow meaningless.
            "duplicate_cells": int(report.duplicate_cells),
            "inter_frame_error_m": float(self.model.inter_frame_error),
        }
        return replace(data, raw_bytes=merged.tobytes())


class DelayedStartMixin:
    """Hold the attack off until the ego has had ``start_step`` decisions to reach speed.

    The supplied metabuilder makes every frame with enough history eligible, so the first
    segment begins at the start of the scenario -- before the ego is moving. Segment choice is
    the attack's own decision (``docs/guides/attacks.md``: "the attack decides which frames
    qualify through ``eligible``"), so this narrows that predicate and changes nothing else:
    ``session.can_start_at`` is still consulted, and ``decision_steps`` / ``max_segments`` /
    ``keep_tail`` keep their meaning.

    Both arms of a before/after comparison must use the same window, or the two attacks are not
    being compared on the same part of the drive.
    """

    def __init__(self, *, start_step: int = 0, activate_after: int = 0, **kwargs):
        super().__init__(**kwargs)
        require_nonnegative_integer(start_step, "start_step")
        require_nonnegative_integer(activate_after, "activate_after")
        self.start_step = int(start_step)
        self.activate_after = int(activate_after)
        if self.activate_after >= self.decision_steps:
            raise ValueError(
                f"activate_after ({self.activate_after}) must leave at least one attacked "
                f"decision in a {self.decision_steps}-decision segment")

    def build_metadata(self, scenario):
        frames = tuple(scenario.frames)
        if not frames:
            return ()
        first = frames[0].position + self.start_step
        with scenario.services.session(scenario.seed) as session:
            def eligible(frame):
                if not session.can_start_at(frame.position):
                    scenario.record_reason(
                        "Frame lacks history or deployment space for a run start")
                    return False
                if frame.position < first:
                    scenario.record_reason(
                        f"Frame precedes the attack's start_step ({self.start_step})")
                    return False
                return True

            result = split_segments(frames, eligible, decision_steps=self.decision_steps,
                                    keep_tail=self.keep_tail)
        return result if self.max_segments is None else result[:self.max_segments]


class DelayedLidarSpoofingAttack(DelayedStartMixin, LidarSpoofingAttack):
    """The supplied ``legacy_additive`` attack, with the same window as the ray-cast arm.

    Nothing about the injection changes -- same sampler, same physical model, same
    :class:`LidarSpoofSensorAction`. Only *when* it acts moves, so this arm and the ray-cast arm
    attack the same decisions of the same drive.
    """

    def create_runtime(self, segment, artifacts):
        return LegacySpoofingAttackRuntime(self, segment)


class _GatedRuntime(AttackRuntime):
    """Hold the injection back for the run's first ``activate_after`` decisions.

    A run covers its segment, so an attack that acts from the first decision gives a recording
    with no un-attacked prefix -- nothing to compare the attacked frames against within the same
    run, and nothing to show the moment the attack begins. Returning no action is the documented
    way to decline a decision: ``AttackRuntime.step`` returns ``()`` by default.
    """

    def __init__(self, attack, segment):
        self.attack = attack
        self.activate_after = int(getattr(attack, "activate_after", 0))
        self._decisions = 0

    def actions(self, context):
        raise NotImplementedError

    def step(self, context):
        index, self._decisions = self._decisions, self._decisions + 1
        return () if index < self.activate_after else self.actions(context)


class RaycastSpoofingAttackRuntime(_GatedRuntime):
    """Hold the per-case model and the ray-cast phantom, and inject them once activated."""

    def __init__(self, attack: "RaycastLidarSpoofingAttack", segment):
        super().__init__(attack, segment)
        self.model = attack.build_model(segment)
        self.beam = attack.build_beam()
        self.phantom_xyz, self.phantom_cell, self.phantom_intensity = attack.build_scan(self.beam)

    def actions(self, context):
        return (RaycastSpoofSensorAction(
            sensor=self.attack.sensor, beam=self.beam, model=self.model,
            phantom_xyz=self.phantom_xyz, phantom_cell=self.phantom_cell,
            phantom_intensity=self.phantom_intensity, active_for_us=0),)


class LegacySpoofingAttackRuntime(_GatedRuntime):
    """The supplied attack's runtime behaviour, held back by the same gate."""

    def __init__(self, attack, segment):
        super().__init__(attack, segment)
        self.model = attack.build_model(segment)
        self.candidate_xyz, self.candidate_intensity = attack.build_candidates(segment)

    def actions(self, context):
        return (LidarSpoofSensorAction(
            sensor=self.attack.sensor, model=self.model,
            candidate_xyz=self.candidate_xyz, candidate_intensity=self.candidate_intensity,
            active_for_us=0),)


class RaycastLidarSpoofingAttack(DelayedStartMixin, LidarSpoofingAttack):
    """``LidarSpoofingAttack`` with ray-cast point generation and the single-return shadow.

    Every option of the supplied attack is accepted unchanged. The extra options describe the
    **sensor's own beam grid**, which must match the LiDAR the scenario spawns, and
    ``intensity_scale`` maps the mesh's relative face brightness onto the sensor's intensity
    scale. ``num_points`` is accepted for compatibility but unused: a beam scan returns however
    many beams the body subtends, which is the point of the change.
    """

    def __init__(self, *, channels: int = 32, upper_fov_deg: float = 2.4,
                 lower_fov_deg: float = -17.6, points_per_second: int = 1_120_000,
                 rotation_frequency: float = 20.0, max_range_m: float = 70.0,
                 azimuth_start_deg: float = -180.0, intensity_scale: float = 1.0,
                 **kwargs):
        super().__init__(**kwargs)
        self.channels = int(channels)
        self.upper_fov_deg = float(upper_fov_deg)
        self.lower_fov_deg = float(lower_fov_deg)
        self.points_per_second = int(points_per_second)
        self.rotation_frequency = float(rotation_frequency)
        self.max_range_m = float(max_range_m)
        self.azimuth_start_deg = float(azimuth_start_deg)
        self.intensity_scale = float(intensity_scale)
        if self.intensity_scale < 0.0:
            raise ValueError("intensity_scale must be nonnegative")
        # Validates channels, fov ordering and range; also fixes the azimuth-bin count.
        self.build_beam()

    def build_beam(self) -> BeamGrid:
        """The sensor's firing grid, from the blueprint attributes the scenario uses."""
        # from_carla_blueprint derives the azimuth-bin count the way CARLA distributes its
        # budget; it takes no azimuth_start_deg, so that is applied afterwards.
        grid = BeamGrid.from_carla_blueprint({
            "channels": self.channels,
            "upper_fov": self.upper_fov_deg,
            "lower_fov": self.lower_fov_deg,
            "points_per_second": self.points_per_second,
            "rotation_frequency": self.rotation_frequency,
            "range": self.max_range_m,
        })
        return dataclasses.replace(grid, azimuth_start_deg=self.azimuth_start_deg)

    def build_scan(self, beam: BeamGrid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ray cast the placed mesh once per case.

        The phantom is fixed in the **sensor** frame, so a pose given relative to the sensor is
        held automatically as the ego drives: ``distance_m`` ahead stays ``distance_m`` ahead.
        """
        ply = Path(self.car_ply) if self.car_ply is not None else DEFAULT_CAR_PLY
        vertices, faces, luminance = load_vehicle_mesh(ply)
        placed = place_object(vertices, distance_m=self.distance_m, lateral_m=self.lateral_m,
                              yaw_deg=self.yaw_deg, sensor_height_m=self.sensor_height_m)
        scan = scan_phantom(beam, placed, faces, luminance,
                            azimuth_center_deg=self.azimuth_center_deg,
                            azimuth_width_deg=self.azimuth_width_deg)
        cell = beam.cell_of(scan.channel, scan.azimuth_bin)
        intensity = np.clip(scan.luminance * self.intensity_scale, 0.0, 1.0)
        return (scan.xyz.astype(np.float64), cell.astype(np.int64),
                intensity.astype(np.float64))

    def create_runtime(self, segment, artifacts):
        return RaycastSpoofingAttackRuntime(self, segment)


__all__ = [
    "DelayedLidarSpoofingAttack",
    "LegacySpoofingAttackRuntime",
    "DelayedStartMixin",
    "RaycastLidarSpoofingAttack",
    "RaycastSpoofSensorAction",
    "RaycastSpoofingAttackRuntime",
]
