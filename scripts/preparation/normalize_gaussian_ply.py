#!/usr/bin/env python3
"""Normalize an arbitrary 3D Gaussian-splat (3DGS) PLY into an AVSecTester insertion asset.

This is an asset-authoring step run on the Docker host, not part of the runtime rendering API. It
rotates, centers and unit-scales a raw 3DGS cloud into the file convention that
``avsectester.rendering.load_gaussian_asset`` reads (longest side 1, x forward, y up, z right). See
the [building Gaussian assets guide](../../docs/guides/building-gaussian-assets.md).

Example::

    python scripts/preparation/normalize_gaussian_ply.py raw.ply asset.ply --rotate y90 --anchor center
"""
from __future__ import annotations

from argparse import ArgumentParser
from collections.abc import Sequence

from avsectester.rendering.gaussians import normalize_gaussian_ply


def main(argv: Sequence[str] | None = None) -> None:
    parser = ArgumentParser(description="Normalize a 3DGS PLY into an insertion asset.")
    parser.add_argument("input_path", help="Raw binary 3DGS PLY to read.")
    parser.add_argument("output_path", help="Normalized asset PLY to write.")
    parser.add_argument("--rotate", nargs="*", default=(), metavar="AXISDEG",
                        help="Axis-plus-degrees tokens applied left to right, e.g. y90 x-90.")
    parser.add_argument("--anchor", choices=("center", "base"), default="center",
                        help="Put the bounding-box center ('center') or bottom center ('base') at the origin.")
    parser.add_argument("--min-opacity", type=float, default=0.0,
                        help="Drop splats below this opacity in [0, 1).")
    parser.add_argument("--crop-percentile", type=float, default=0.0,
                        help="Ignore this percent of extreme coordinates per axis when measuring the box.")
    args = parser.parse_args(argv)
    summary = normalize_gaussian_ply(
        args.input_path, args.output_path, rotate=tuple(args.rotate), anchor=args.anchor,
        min_opacity=args.min_opacity, crop_percentile=args.crop_percentile)
    print(f"wrote {summary['gaussians']} gaussians, extent {summary['extent']}, "
          f"longest side {summary['longest_side']:.4f}")


if __name__ == "__main__":
    main()
