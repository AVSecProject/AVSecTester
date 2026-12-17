"""Scan a phantom mesh with a beam grid: what a LiDAR would actually report off a fake vehicle.

This replaces area-weighted mesh-surface sampling. Sampling a surface answers "where is the car?";
scanning it with the sensor's own beams answers "what would this sensor report?", and the two
differ in the ways a reviewer notices:

* **Ring structure.** Surface sampling scatters points at arbitrary elevations, so they sit
  nowhere near the 16 real laser angles. A beam scan puts every point exactly on a beam, because
  the beam is where the ray came from. ``BeamGrid.off_beam_fraction`` goes from ~1.0 to 0.0.
* **Self-occlusion.** Surface sampling returns the far side of the car, the inside of the cabin
  and the hidden faces of the wheels, because every triangle is equally likely. Taking only the
  **first** hit along each ray drops all of them for free -- no visibility pass, no normals, no
  winding assumptions.
* **Density falls off with range.** A surface sample of ``num_points`` yields ``num_points`` at
  any distance. A beam scan yields however many beams the car subtends, so a car at 25 m returns
  far fewer points than the same car at 10 m, exactly as a real one does.

The azimuthal spoofable window of NDSS 2024 (Table III) is applied to the **beams**, before any
ray is cast, rather than to the points afterwards. That is both cheaper and more faithful: an
attacker cannot aim a beam that the sensor never fires into the attacked wedge.

Everything is in the right-handed sensor frame, sensor at the origin, metres.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .beam_model import BeamGrid
from .raycast import first_hit


def _wrapped(angle: np.ndarray) -> np.ndarray:
    """Wrap angles into (-pi, pi]."""
    return np.arctan2(np.sin(angle), np.cos(angle))


@dataclass(frozen=True)
class PhantomScan:
    """The returns a beam grid produces off a placed phantom mesh.

    Every array is parallel and ``(N,)``-shaped except ``xyz`` which is ``(N, 3)``. ``channel``
    and ``azimuth_bin`` are the firing cell the return came from, so they are exact beam indices
    rather than values recovered from geometry. ``azimuth`` and ``elevation`` are the grid's own
    angles for that cell, and ``distance`` is the first-hit range along the ray, so
    ``xyz == direction * distance`` holds exactly.
    """

    xyz: np.ndarray
    distance: np.ndarray
    channel: np.ndarray
    azimuth_bin: np.ndarray
    azimuth: np.ndarray
    elevation: np.ndarray
    luminance: np.ndarray

    def __len__(self) -> int:
        return len(self.distance)

    def select(self, mask: np.ndarray) -> "PhantomScan":
        """Return the subset selected by a boolean mask or index array."""
        return PhantomScan(self.xyz[mask], self.distance[mask], self.channel[mask],
                           self.azimuth_bin[mask], self.azimuth[mask], self.elevation[mask],
                           self.luminance[mask])

    def with_distance(self, distance: np.ndarray) -> "PhantomScan":
        """Return a copy at new ranges along the same rays, keeping every angle exact.

        Used to apply the NDSS physical model's along-ray displacement: only the range changes,
        so ``channel``, ``azimuth_bin``, ``azimuth`` and ``elevation`` stay bit-identical and the
        return never leaves its firing cell.
        """
        distance = np.asarray(distance, dtype=np.float64)
        if distance.shape != self.distance.shape:
            raise ValueError("distance must have one value per return")
        cos_e = np.cos(self.elevation)
        xyz = np.stack([distance * cos_e * np.cos(self.azimuth),
                        distance * cos_e * np.sin(self.azimuth),
                        distance * np.sin(self.elevation)], axis=1)
        return PhantomScan(xyz, distance, self.channel, self.azimuth_bin, self.azimuth,
                           self.elevation, self.luminance)


def _candidate_cells(beam: BeamGrid, vertices: np.ndarray, *, azimuth_center_deg: float,
                     azimuth_width_deg: float, margin_bins: int,
                     margin_channels: int) -> tuple[np.ndarray, np.ndarray]:
    """Firing cells worth testing: the mesh's angular footprint, clipped to the attack window."""
    az = np.arctan2(vertices[:, 1], vertices[:, 0])
    elevation = np.arctan2(vertices[:, 2], np.hypot(vertices[:, 0], vertices[:, 1]))

    # Resolve the +-pi seam before taking a span, as in raycast._azimuth_buckets.
    lo, hi = az.min(), az.max()
    if hi - lo > math.pi:
        shifted = np.where(az < 0.0, az + 2.0 * math.pi, az)
        lo, hi = shifted.min(), shifted.max()
    first = int(np.floor((lo - math.radians(beam.azimuth_start_deg)) / beam.azimuth_step_rad))
    last = int(np.ceil((hi - math.radians(beam.azimuth_start_deg)) / beam.azimuth_step_rad))
    bins = np.arange(first - margin_bins, last + margin_bins + 1) % beam.azimuth_bins

    # Keep only bins inside the spoofable window, decided on the signed angular distance so the
    # window is handled correctly wherever it sits (same rule as LidarInjectionModel).
    if azimuth_width_deg < 360.0:
        offset = _wrapped(beam.azimuths_rad()[bins] - math.radians(azimuth_center_deg))
        bins = bins[np.abs(offset) <= math.radians(azimuth_width_deg) / 2.0 + 1e-12]

    beams = beam.elevations_rad()
    inside = np.flatnonzero((beams >= elevation.min() - 1e-9) & (beams <= elevation.max() + 1e-9))
    if len(inside):
        first_ch = max(0, int(inside.min()) - margin_channels)
        last_ch = min(beam.channels - 1, int(inside.max()) + margin_channels)
        channels = np.arange(first_ch, last_ch + 1)
    else:
        channels = beam.nearest_channel_of(np.array([float(np.median(elevation))]))
    if not len(bins) or not len(channels):
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    grid_ch, grid_bin = np.meshgrid(channels, bins, indexing="ij")
    return grid_ch.ravel().astype(np.int64), grid_bin.ravel().astype(np.int64)


def scan_phantom(beam: BeamGrid, vertices: np.ndarray, faces: np.ndarray,
                 face_luminance: np.ndarray | None = None, *,
                 azimuth_center_deg: float = 0.0, azimuth_width_deg: float = 90.0,
                 margin_bins: int = 2, margin_channels: int = 1) -> PhantomScan:
    """Cast ``beam``'s rays at a placed mesh and return the first hit of each.

    ``vertices`` must already be in the sensor frame (see
    :func:`avsec_user_attacks.meshes.place_object`). ``faces`` indexes them, and
    ``face_luminance`` gives a relative ~[0, 1] brightness per triangle, carried through to the
    hit so the encoder can map it onto the sensor's intensity scale.

    Only cells inside the mesh's angular footprint **and** the spoofable window are fired, and
    returns beyond ``beam.max_range_m`` are dropped rather than clamped. Returns are ordered by
    ``(channel, azimuth_bin)``.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3 or not len(verts):
        raise ValueError("vertices must be a nonempty (N, 3) sensor-frame array")
    tris = np.asarray(faces, dtype=np.int64)
    luminance = (np.full(len(tris), 0.5) if face_luminance is None
                 else np.asarray(face_luminance, dtype=np.float64))
    if luminance.shape != (len(tris),):
        raise ValueError("face_luminance must have one value per face")

    channel, azimuth_bin = _candidate_cells(
        beam, verts, azimuth_center_deg=azimuth_center_deg, azimuth_width_deg=azimuth_width_deg,
        margin_bins=margin_bins, margin_channels=margin_channels)
    if not len(channel):
        return _empty_scan()

    directions = beam.directions(channel, azimuth_bin)
    distance, triangle = first_hit(directions, verts, tris)
    keep = np.isfinite(distance) & (distance <= beam.max_range_m) & (triangle >= 0)
    if not keep.any():
        return _empty_scan()

    channel, azimuth_bin = channel[keep], azimuth_bin[keep]
    distance, triangle = distance[keep], triangle[keep]
    order = np.lexsort((azimuth_bin, channel))
    channel, azimuth_bin = channel[order], azimuth_bin[order]
    distance, triangle = distance[order], triangle[order]

    azimuth = beam.azimuths_rad()[azimuth_bin]
    elevation = beam.elevations_rad()[channel]
    cos_e = np.cos(elevation)
    xyz = np.stack([distance * cos_e * np.cos(azimuth), distance * cos_e * np.sin(azimuth),
                    distance * np.sin(elevation)], axis=1)
    return PhantomScan(xyz, distance, channel, azimuth_bin, azimuth, elevation,
                       luminance[triangle])


def _empty_scan() -> PhantomScan:
    return PhantomScan(np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.int64),
                       np.zeros(0, np.int64), np.zeros(0), np.zeros(0), np.zeros(0))


__all__ = [
    "PhantomScan",
    "scan_phantom",
]
