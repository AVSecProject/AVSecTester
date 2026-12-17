"""Range-image view of a cloud, and the single-return merge that produces the shadow.

Why a range image is exact here
------------------------------
Measured on a recorded CARLA cloud: 26446 points occupy 26446 distinct ``(channel, azimuth_bin)``
cells -- **zero duplicates**, 91.8% of the 16 x 1800 grid filled. The mapping from cloud to grid
is therefore injective, so the range image loses nothing and the inverse is unambiguous.

The single-return sensor model
------------------------------
A mechanical spinning LiDAR in strongest/first-return mode latches **one** range per firing. When
a spoofed pulse arrives before the genuine reflection of the same beam, the sensor records the
spoofed range and the real surface behind it is simply never reported -- the detector sees a
shadow. This is a property of the *sensor*, not an extra capability of the attacker: nothing here
assumes the adversary can delete points. It assumes only that the attacker's pulse is earlier,
which is the same assumption that lets the pulse be recorded at all.

The merge is therefore a cell-wise ``min``:

=================================  ===============================================
cell state                         result
=================================  ===============================================
phantom nearer than background     phantom replaces it -- this is the shadow
background nearer than phantom     phantom return dropped (a real object occludes it)
cell empty (sky / beyond range)    phantom inserted
phantom beyond ``max_range_m``     dropped
=================================  ===============================================

Point count stays nearly constant: ``n_out = n_background + inserted_into_empty_cells``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .beam_model import BeamGrid


@dataclass(frozen=True)
class MergeReport:
    """Counts describing one single-return merge, for receipts and the comparison tables."""

    background_points: int
    phantom_candidates: int
    phantom_kept: int
    background_replaced: int
    phantom_occluded: int
    inserted_into_empty: int
    total_points: int
    duplicate_cells: int

    def as_dict(self) -> dict[str, int]:
        return {
            "background_points": self.background_points,
            "phantom_candidates": self.phantom_candidates,
            "phantom_kept": self.phantom_kept,
            "background_replaced": self.background_replaced,
            "phantom_occluded": self.phantom_occluded,
            "inserted_into_empty": self.inserted_into_empty,
            "total_points": self.total_points,
            "duplicate_cells": self.duplicate_cells,
        }


def background_cells(beam: BeamGrid, channel: np.ndarray,
                     azimuth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(cell_id, azimuth_bin)`` for a cloud's channel and azimuth arrays.

    ``azimuth`` is in radians in whatever range convention the cloud uses; binning wraps, so both
    [-pi, pi] and [0, 2pi) give the same bins.
    """
    azimuth_bin = beam.azimuth_bin_of(azimuth)
    channel = np.asarray(channel, dtype=np.int64)
    return beam.cell_of(channel, azimuth_bin), azimuth_bin


def duplicate_cell_count(cell: np.ndarray) -> int:
    """Number of cells holding more than one point. Zero for a well-formed single-return cloud."""
    if not len(cell):
        return 0
    _, counts = np.unique(np.asarray(cell), return_counts=True)
    return int((counts > 1).sum())


def single_return_merge(beam: BeamGrid, *, background_cell: np.ndarray,
                        background_distance: np.ndarray, phantom_cell: np.ndarray,
                        phantom_distance: np.ndarray,
                        ) -> tuple[np.ndarray, np.ndarray, MergeReport]:
    """Resolve each firing cell to its single nearest return.

    Returns ``(keep_background, keep_phantom, report)``: boolean masks over the two inputs that
    together form the merged cloud. ``background_distance`` and ``phantom_distance`` must be true
    ranges from the sensor, which for the phantom means **after** any along-ray displacement, so
    the comparison is between the ranges the sensor would actually latch.

    When several phantom returns share a cell (impossible from
    :func:`~avsec_user_attacks.phantom.scan_phantom`, but cheap to guarantee) only the nearest
    survives, preserving the one-return-per-firing invariant.
    """
    bg_cell = np.asarray(background_cell, dtype=np.int64)
    bg_dist = np.asarray(background_distance, dtype=np.float64)
    ph_cell = np.asarray(phantom_cell, dtype=np.int64)
    ph_dist = np.asarray(phantom_distance, dtype=np.float64)
    if bg_cell.shape != bg_dist.shape or ph_cell.shape != ph_dist.shape:
        raise ValueError("cell and distance arrays must be parallel")

    keep_phantom = np.ones(len(ph_cell), dtype=bool)
    keep_background = np.ones(len(bg_cell), dtype=bool)
    candidates = len(ph_cell)
    if not candidates:
        return keep_background, keep_phantom, MergeReport(
            len(bg_cell), 0, 0, 0, 0, 0, len(bg_cell), duplicate_cell_count(bg_cell))

    # Keep only the nearest phantom return per cell.
    order = np.lexsort((ph_dist, ph_cell))
    first_of_cell = np.ones(len(order), dtype=bool)
    first_of_cell[1:] = ph_cell[order][1:] != ph_cell[order][:-1]
    keep_phantom[:] = False
    keep_phantom[order[first_of_cell]] = True

    # Range of the background return occupying each phantom cell, inf where the cell is empty.
    occupied = np.full(beam.cell_count, np.inf, dtype=np.float64)
    if len(bg_cell):
        # A duplicate background cell keeps its nearest return, matching the sensor model.
        bg_order = np.argsort(-bg_dist, kind="stable")
        occupied[bg_cell[bg_order]] = bg_dist[bg_order]
    rival = occupied[ph_cell]

    occluded = keep_phantom & (rival < ph_dist)
    keep_phantom &= ~occluded
    inserted = keep_phantom & ~np.isfinite(rival)
    replacing = keep_phantom & np.isfinite(rival)

    replaced_cells = np.unique(ph_cell[replacing])
    if len(bg_cell) and len(replaced_cells):
        keep_background = ~np.isin(bg_cell, replaced_cells)

    report = MergeReport(
        background_points=len(bg_cell),
        phantom_candidates=candidates,
        phantom_kept=int(keep_phantom.sum()),
        background_replaced=int((~keep_background).sum()),
        phantom_occluded=int(occluded.sum()),
        inserted_into_empty=int(inserted.sum()),
        total_points=int(keep_background.sum() + keep_phantom.sum()),
        duplicate_cells=0,
    )
    merged_cells = np.concatenate([bg_cell[keep_background], ph_cell[keep_phantom]])
    report = MergeReport(**{**report.as_dict(),
                            "duplicate_cells": duplicate_cell_count(merged_cells)})
    return keep_background, keep_phantom, report


def to_image(beam: BeamGrid, cell: np.ndarray, value: np.ndarray,
             fill: float = np.nan) -> np.ndarray:
    """Scatter per-point ``value`` into a ``(channels, azimuth_bins)`` image for plotting."""
    image = np.full(beam.cell_count, fill, dtype=np.float64)
    cell = np.asarray(cell, dtype=np.int64)
    if len(cell):
        image[cell] = np.asarray(value, dtype=np.float64)
    return image.reshape(beam.channels, beam.azimuth_bins)


__all__ = [
    "MergeReport",
    "background_cells",
    "duplicate_cell_count",
    "single_return_merge",
    "to_image",
]
